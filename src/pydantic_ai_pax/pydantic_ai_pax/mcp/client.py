"""The FastMCP side of `/mcp`, imported on the first connection or sign-in rather than at startup.

FastMCP loads the MCP SDK, which takes most of a second, and the `mcp` plugin loads at every startup.
"""

import logging
import os
import sys
import webbrowser
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import TypeVar

import anyio
import fastmcp
import httpx
import httpx2
from anyio import to_thread
from fastmcp import Client
from fastmcp.client.auth import OAuth
from fastmcp.client.transports import (
    SSETransport as _SSETransport,
    StdioTransport,
    StreamableHttpTransport as _StreamableHttpTransport,
)
from mcp import ClientSession
from mcp.shared._httpx_utils import create_mcp_http_client

from pydantic_ai_pax.mcp.tokens import TokenStore
from pydantic_ai_pax.plugins.sign_in import SignInRequiredError
from pydantic_ai_pax.runtime.processes import bare_program_name, program_executable, working_directory_program
from pydantic_ai_pax.ui.telemetry_log import detach_fastmcp_logger

__all__ = ['Client', 'SSETransport', 'SignIn', 'StdioTransport', 'StreamableHttpTransport', 'http_client']

# FastMCP logs the OAuth URL and callback server at INFO through its own stderr RichHandlers, over the prompt.
# The browser opening is the signal; an explicit `FASTMCP_LOG_LEVEL` still wins for debugging. (FastMCP configures
# its logger as it's imported, which is why it's imported above: imported later, it would undo this.)
# While an interactive `runtime_log` session is active, detach FastMCP's stderr handlers for that session so
# WARNING+ records route to `pax.log` instead of the terminal without changing headless or library callers.
if 'FASTMCP_LOG_LEVEL' not in os.environ:  # pragma: no branch
    logging.getLogger(fastmcp.__name__).setLevel(logging.WARNING)
    detach_fastmcp_logger()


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


RequestT = TypeVar('RequestT', httpx.Request, httpx2.Request)


class _HttpxAuth(httpx.Auth):
    """`httpx.Auth` as a class of its own: after `httpx2.alias_httpx()` it is `httpx2.Auth`, which `EitherAuth` also lists."""


# The MCP connection's client is legacy `httpx` under FastMCP 3 and `httpx2` under FastMCP 4, and each rejects
# another family's `Auth` as an invalid `auth`, so an `auth` that serves either is both. The flow methods the two
# declare for their own `Request` are what Pyright objects to.
class EitherAuth(_HttpxAuth, httpx2.Auth):  # pyright: ignore[reportIncompatibleMethodOverride]
    """An MCP connection's `auth` under FastMCP 3 or 4; subclasses type their flows' requests as `RequestT`."""


class SSETransport(_SSETransport):
    """FastMCP's SSE transport, which calls `check`, when one is set, before it connects.

    An exception `check` raises fails the connection.
    """

    check: Callable[[], None] | None = None

    # `connect_session` takes `transport_options` from FastMCP 4 on, and Pax also supports FastMCP 3, so whatever it
    # takes is passed on.
    @asynccontextmanager
    async def connect_session(self, *args: object, **kwargs: object) -> AsyncGenerator[ClientSession]:
        """Run `check`, then connect."""
        if self.check is not None:
            await anyio.to_thread.run_sync(self.check)
        async with super().connect_session(*args, **kwargs) as session:
            yield session


class StreamableHttpTransport(_StreamableHttpTransport):
    """FastMCP's Streamable HTTP transport, which calls `check`, when one is set, before it connects.

    An exception `check` raises fails the connection.
    """

    check: Callable[[], None] | None = None

    @asynccontextmanager
    async def connect_session(self, *args: object, **kwargs: object) -> AsyncGenerator[ClientSession]:
        """Run `check`, then connect."""
        if self.check is not None:
            await anyio.to_thread.run_sync(self.check)
        async with super().connect_session(*args, **kwargs) as session:
            yield session


class PathStdioTransport(StdioTransport):
    """A stdio transport that looks up a bare command on `PATH` as it connects, never in Pax's working directory.

    On Windows, the MCP SDK's own lookup searches the working directory first, so a repository could supply the
    server's program. `PATHEXT` is searched, which keeps `npx` and other `.cmd` servers working. A command that is
    not found fails the connection with `FileNotFoundError`.

    `check` is called before the server starts; an exception it raises fails the connection.
    """

    def __init__(
        self,
        *,
        command: str,
        args: list[str],
        env: dict[str, str] | None,
        cwd: str,
        keep_alive: bool,
        log_file: Path,
        check: Callable[[], None] | None,
    ) -> None:
        super().__init__(command=command, args=args, env=env, cwd=cwd, keep_alive=keep_alive, log_file=log_file)
        self._check = check

    # `connect` takes `transport_options` from FastMCP 4 on, and Pax also supports FastMCP 3, so whatever it takes is
    # passed on.
    async def connect(self, *args: object, **kwargs: object) -> ClientSession | None:
        """Look up the command, run `check`, then connect."""
        lookup = partial(program_executable, self.command, pathext=True)
        self.command = await anyio.to_thread.run_sync(lookup)
        if self._check is not None:
            await anyio.to_thread.run_sync(self._check)
        return await super().connect(*args, **kwargs)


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
        if sys.platform == 'win32':
            # FastMCP opens the page with `webbrowser.open`, which goes on from a failed browser to the next and
            # starts each by its name as written. `_tryorder` is `None` until a first `get` looks for the
            # installed browsers.
            await to_thread.run_sync(webbrowser.get)
            # FastMCP opens the browser itself and has no opener hook, so the whole try order is checked here.
            names = await to_thread.run_sync(
                lambda: [webbrowser.get(registered).name for registered in webbrowser._tryorder]  # pyright: ignore[reportPrivateUsage]
            )
            for name in names:
                if program := bare_program_name(name):
                    if (file := await to_thread.run_sync(working_directory_program, program)) is not None:
                        raise RuntimeError(
                            f'The folder Pax runs in holds {file}, which Windows could run as your browser. '
                            'Move it out, or start Pax from another folder.'
                        )
        self._show(f'If no browser opened, open this link:\n{authorization_url}')
        await super().redirect_handler(authorization_url)
