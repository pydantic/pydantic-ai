"""Shared helpers for capabilities that connect to hosted MCP servers."""

from __future__ import annotations

import warnings
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from os import environ
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pydantic_ai.exceptions import UserError
from pydantic_ai.tools import AgentDepsT, RunContext, ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, DynamicToolset, PreparedToolset
from pydantic_ai_harness._combine import CapabilityT, one_per_id
from pydantic_ai_harness._warn import HarnessDeprecationWarning, MCPReadOnlyNoToolsWarning

if TYPE_CHECKING:
    from pydantic_ai.mcp import MCPToolsetClient


def one_connection(capabilities: Sequence[CapabilityT]) -> CapabilityT:
    """Resolve hosted MCP capabilities that share an `id`: one connection stated twice is one, two that disagree raise."""
    return one_per_id(capabilities, remedy='Give each its own `id` and `tool_prefix`')


def credential(auth: str | None, *, env: str | None, service: str) -> str:
    """The API key or token to connect with: `auth`, else the `env` variable. An empty string counts as unset."""
    if not auth and env is not None:
        auth = environ.get(env)
    if not auth:
        raise UserError(
            f'Set `{env}` or pass `auth` to connect to {service}.' if env else f'Pass `auth` to connect to {service}.'
        )
    return auth


def check_url(url: str, *, owner: str, secret: str, allow_http: bool = False) -> None:
    """Require an `https://` `url`, since `secret` travels in a header; a plain `http://` one raises unless `allow_http`.

    With `allow_http`, a plain `http://` URL warns instead.
    """
    # The URL is left out of both messages, as it may carry credentials.
    try:
        parts = urlsplit(url)
        scheme, hostname = parts.scheme, parts.hostname
    except ValueError:
        scheme = hostname = None
    if scheme not in ('https', 'http') or (scheme == 'http' and not allow_http) or not hostname:
        raise UserError('`url` must be an `https://` URL. Pass `client` to connect another way.')
    if scheme == 'http':
        # Plain `http://` sends the secret unencrypted, even to a loopback host when an `HTTP_PROXY` is set.
        # It worked before, so it warns now and is to raise in a future release.
        warnings.warn(
            f'`{owner}` sends the {secret} unencrypted to a plain `http://` `url`. Use an `https://` URL, or pass '
            '`client` to connect another way; a plain `http://` URL will raise in a future release.',
            HarnessDeprecationWarning,
            stacklevel=4,
        )


def per_run_connection(
    auth: Callable[[RunContext[AgentDepsT]], str | None | Awaitable[str | None]],
    connect: Callable[[str], AbstractToolset[AgentDepsT]],
    *,
    id: str | None,
    expects: str = 'an API key or token',
) -> DynamicToolset[AgentDepsT]:
    """Call `auth`, sync or async, at the start of each run and `connect` with its token; `None` or `''` means no tools.

    `auth` is bound when the toolset is built, as a string `auth` is; per-run state comes from its `ctx`.
    Registered once under a fixed `id`, as durable execution requires. `expects` names the token in the error raised
    when `auth` returns `'oauth'`.
    """

    async def connect_for_run(ctx: RunContext[AgentDepsT]) -> AbstractToolset[AgentDepsT] | None:
        token = auth(ctx)
        if isinstance(token, Awaitable):
            token = await token
        if token == 'oauth':
            # FastMCP reads 'oauth' as "log in through a browser", which would hang a server run.
            raise UserError(f"The `auth` function must return {expects}, not 'oauth'.")
        return connect(token) if token else None

    return DynamicToolset(connect_for_run, per_run_step=False, id=id)


def hosted_toolset(
    client: MCPToolsetClient | None,
    auth: str | Callable[[RunContext[AgentDepsT]], str | None | Awaitable[str | None]] | None,
    connect: Callable[[str | None], AbstractToolset[AgentDepsT]],
    *,
    id: str | None,
    include_instructions: bool,
    expects: str = 'an API key or token',
) -> AbstractToolset[AgentDepsT]:
    """Connect through `client` when given, else `connect` with `auth`: per run when it is a function, else once."""
    if client is not None:
        from pydantic_ai.mcp import MCPToolset

        return MCPToolset(own_session(client), id=id, include_instructions=include_instructions)
    if callable(auth):
        return per_run_connection(auth, connect, id=id, expects=expects)
    return connect(auth)


def own_session(client: MCPToolsetClient) -> MCPToolsetClient:
    """A fresh copy of a `fastmcp.Client` on an HTTP or in-memory transport, so each toolset opens its own session.

    Toolsets sharing one `Client` share its session: once it drops, none can reconnect until all have exited.
    A connected client, or one on a transport that keeps one connection for all its clients (stdio), is kept.
    """
    from fastmcp import Client
    from fastmcp.client.transports import FastMCPTransport, SSETransport, StreamableHttpTransport

    per_session = (StreamableHttpTransport, SSETransport, FastMCPTransport)
    if isinstance(client, Client) and isinstance(client.transport, per_session) and not client.is_connected():
        return client.new()
    return client


def prefixed_toolset(toolset: AbstractToolset[AgentDepsT], prefix: str | None) -> AbstractToolset[AgentDepsT]:
    """Prefix the server's tool names with `prefix` and `_`; `None` keeps them as the server names them."""
    return toolset if prefix is None else toolset.prefixed(prefix)


def is_read_only(tool: ToolDefinition) -> bool:
    """Whether the server explicitly marks a tool read-only."""
    match (tool.metadata or {}).get('annotations'):
        case {'readOnlyHint': True}:
            return True
        case _:
            return False


@dataclass
class _IdentifiedPreparedToolset(PreparedToolset[AgentDepsT]):
    """A `PreparedToolset` that keeps the wrapped toolset's `id`, so durable execution can still find it by that id."""

    @property
    def id(self) -> str | None:
        return self.wrapped.id


def read_only_toolset(toolset: AbstractToolset[AgentDepsT], *, keep_id: bool = False) -> AbstractToolset[AgentDepsT]:
    """Keep tools marked as read-only and warn when the filter removes every tool.

    `keep_id=True` gives the filtered toolset the wrapped toolset's `id`; otherwise it has none, like any wrapper.
    """

    def prepare_read_only(_ctx: RunContext[AgentDepsT], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
        read_only_tools = [tool for tool in tool_defs if is_read_only(tool)]
        if tool_defs and not read_only_tools:
            warnings.warn(
                f'`read_only=True` removed every tool from {toolset.label} because none was marked with '
                '`readOnlyHint: true`. '
                'Disable `read_only` or configure the server to publish read-only annotations, or filter '
                '`MCPReadOnlyNoToolsWarning` if this is intended.',
                MCPReadOnlyNoToolsWarning,
                stacklevel=2,
            )
        return read_only_tools

    if keep_id:
        return _IdentifiedPreparedToolset(toolset, prepare_read_only)
    return toolset.prepared(prepare_read_only)
