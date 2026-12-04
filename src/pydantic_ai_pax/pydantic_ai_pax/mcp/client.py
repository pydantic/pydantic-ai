"""The FastMCP side of `/mcp`, imported on the first connection or sign-in rather than at startup.

FastMCP loads the MCP SDK, which takes most of a second, and the `mcp` plugin loads at every startup.
"""

import logging
import os
from collections.abc import Callable, Coroutine
from functools import partial
from typing import Concatenate, ParamSpec, TypeVar

import anyio
import fastmcp
import httpx2
from fastmcp import Client
from fastmcp.client.auth import OAuth
from fastmcp.client.transports import SSETransport, StdioTransport, StreamableHttpTransport
from mcp.shared._httpx_utils import create_mcp_http_client

from pydantic_ai_pax.mcp.tokens import TokenStore
from pydantic_ai_pax.plugins.sign_in import SignInRequiredError
from pydantic_ai_pax.runtime.processes import program_executable

__all__ = ['Client', 'SSETransport', 'SignIn', 'StreamableHttpTransport', 'http_client']

# FastMCP logs the OAuth URL and callback server at INFO through its own handler, over the prompt.
# The browser opening is the signal; an explicit `FASTMCP_LOG_LEVEL` still wins for debugging. (FastMCP sets
# its logger's level as it's imported, which is why it's imported above: imported later, it would undo this.)
if 'FASTMCP_LOG_LEVEL' not in os.environ:  # pragma: no branch
    logging.getLogger(fastmcp.__name__).setLevel(logging.WARNING)


def http_client(
    headers: dict[str, str] | None = None,
    timeout: httpx2.Timeout | None = None,
    auth: httpx2.Auth | None = None,
    follow_redirects: bool = False,
) -> httpx2.AsyncClient:
    """Do not let a configured endpoint redirect MCP requests to another server.

    The MCP SDK builds the client, so it is the HTTPX the installed FastMCP drives: legacy `httpx` under
    FastMCP 3, `httpx2` under FastMCP 4, where a browser sign-in (`SignIn`) is an `httpx2.Auth` that a legacy
    client rejects. The annotations name `httpx2`, the generation this workspace locks.
    FastMCP passes `follow_redirects=True` to every client factory; it is accepted and overridden.
    """
    del follow_redirects
    client = create_mcp_http_client(headers=headers, timeout=timeout, auth=auth)
    client.follow_redirects = False
    return client


_Params = ParamSpec('_Params')
_Result = TypeVar('_Result')


def _from_path(
    connect: Callable[Concatenate[StdioTransport, _Params], Coroutine[object, object, _Result]],
) -> Callable[Concatenate[StdioTransport, _Params], Coroutine[object, object, _Result]]:
    """`connect`, run after the transport's command is looked up. It takes whatever the installed FastMCP's does."""

    async def connect_from_path(transport: StdioTransport, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result:
        lookup = partial(program_executable, transport.command, pathext=True)
        transport.command = await anyio.to_thread.run_sync(lookup)
        return await connect(transport, *args, **kwargs)

    return connect_from_path


class PathStdioTransport(StdioTransport):
    """A stdio transport that looks up a bare command on `PATH` as it connects, never in Pax's working directory.

    On Windows, the MCP SDK's own lookup searches the working directory first, so a repository could supply the
    server's program. `PATHEXT` is searched, which keeps `npx` and other `.cmd` servers working. A command that is
    not found fails the connection with `FileNotFoundError`.
    """

    # Not a `def`: `connect` takes `transport_options` from FastMCP 4 on, and Pax also supports FastMCP 3.
    # Pyright reports only that the wrapper takes `self` by position.
    connect = _from_path(StdioTransport.connect)  # pyright: ignore[reportAssignmentType]


class SignIn(OAuth):
    """A browser sign-in whose tokens persist under `name`; FastMCP refreshes them or opens the browser on connect."""

    def __init__(self, name: str, *, callback_host: str = '127.0.0.1') -> None:
        """Tokens go to the `mcp-NAME` credential; see `TokenStore`."""
        self.tokens = TokenStore(name)
        super().__init__(client_name='Pax', callback_host=callback_host, token_storage=self.tokens)


class StoredOnly(SignIn):
    """For runs: stored tokens, refreshed when they expire, and a `SignInRequiredError` where FastMCP would open a browser."""

    def __init__(self, name: str, *, callback_host: str, refusal: str) -> None:
        super().__init__(name, callback_host=callback_host)
        self._refusal = refusal

    async def redirect_handler(self, authorization_url: str) -> None:
        raise SignInRequiredError(self._refusal)


class Shown(SignIn):
    """For `OAuthSignIn.sign_in`: show the link too, for a browser that does not open (over SSH, say)."""

    def __init__(self, name: str, *, callback_host: str, show: Callable[[str], object]) -> None:
        super().__init__(name, callback_host=callback_host)
        self._show = show

    async def redirect_handler(self, authorization_url: str) -> None:
        self._show(f'If no browser opened, open this link:\n{authorization_url}')
        await super().redirect_handler(authorization_url)
