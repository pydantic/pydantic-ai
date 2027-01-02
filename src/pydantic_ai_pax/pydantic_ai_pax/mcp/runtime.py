"""Server lifecycle: which servers exist, which the agent may use, and which hold a connection.

Enabled servers are offered to every run, by default as the on-demand capability `mcp_NAME`: the model
sees one catalog line until it loads it, and only then does a run connect the server and list its tools.
A server with `"defer_loading": false` is eager instead: the first prompt (or `/mcp start`) connects it.
A server has the `authority` it sets, capped by where it is configured: a project file's servers never have more than
the session's folder trust gives the folder, so in an untrusted folder the capability is `'none'`, eager or on demand
(see `MCPServers.authority`).
A connected server holds the connection open between prompts, which the dashboard reports as `running`.
A server that fails to connect is marked `error` and cannot fail the prompt: an eager one is left out, an
on-demand one keeps its catalog line, so the catalog stays the same for the conversation.
`stop` releases the connection and disables the server.

An OAuth server connects with its stored sign-in only; `/mcp auth NAME` is the one place that opens the browser.
Signed out, it is marked `error` with that hint instead of holding the prompt up for a sign-in.
"""

import time
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeVar

from anyio import CancelScope, get_cancelled_exc_class, to_thread

from pydantic_ai import RunContext
from pydantic_ai.capabilities import MCP, AbstractCapability, CombinedCapability
from pydantic_ai.messages import Authority
from pydantic_ai.models._transport_errors import redact_echoed_header_value
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, ToolsetTool
from pydantic_ai_pax.mcp.settings import (
    RemoteServer,
    Server,
    Servers,
    SSEServer,
    StdioServer,
    missing,
    resolve,
)
from pydantic_ai_pax.mcp.store import MCPStore, project_root
from pydantic_ai_pax.mcp.tokens import OAuthSignIn, TokenStore
from pydantic_ai_pax.plugins.sign_in import SignInRequiredError, not_signed_in

if TYPE_CHECKING:
    from pydantic_ai.mcp import MCPToolset

Source = Literal['user', 'plugin', 'project']
State = Literal['running', 'ready', 'stopped', 'error']

_ErrorT = TypeVar('_ErrorT', bound=BaseException)


class _StartRefusedError(RuntimeError):
    """A project server Pax will not start until it is accepted; the message is for the user."""


def capability_id(name: str) -> str:
    """The server's toolset and on-demand capability id; fixed, so a resumed conversation keeps it loaded."""
    return f'mcp_{name}'


@dataclass(frozen=True, kw_only=True)
class ServerEntry:
    """A configured server and the file it came from."""

    name: str
    server: Server
    source: Source
    path: Path | None = None
    """The file that defines the server; `None` for plugin settings."""

    @property
    def origin(self) -> tuple[Source, Path | None, str]:
        """The definition, so session state does not pass to another source's server of the same name."""
        return self.source, self.path, self.name


@dataclass(kw_only=True)
class _Connection:
    origin: tuple[Source, Path | None, str]
    server: Server
    toolset: 'MCPToolset[None]'
    prefixed: AbstractToolset[None]
    """`toolset` with the server's name prefix, built once so a run step sees the same toolset again."""
    stack: AsyncExitStack | None = None
    started: float | None = None
    error: str | None = None
    refused: bool = False
    """Whether `error` is a `_StartRefusedError`."""
    tools: tuple[str, ...] = field(default_factory=tuple[str, ...])


_RANK: dict[Authority, int] = {'none': 0, 'user': 1, 'operator': 2}


def _shape(server: Server) -> Server:
    """The configuration a connection depends on; `enabled`, `defer_loading`, `description` and `authority` keep it."""
    return server.model_copy(update={'enabled': True, 'defer_loading': False, 'description': None, 'authority': None})


class MCPServers:
    """Merge the configured sources and own every held connection."""

    def __init__(
        self, store: MCPStore, plugin_servers: Servers | None = None, *, notify: Callable[[str], None] | None = None
    ) -> None:
        """`plugin_servers` come from `/plugins add mcp` settings, kept for existing configurations.

        `notify` is told when a server's `authority` setting is capped by where it is configured, and when a run
        could not start a project server because it is no longer accepted.
        """
        self.store = store
        self._notify = notify
        self._capped: set[tuple[tuple[Source, Path | None, str], Authority | None, Authority]] = set()
        self._plugin_servers = plugin_servers or {}
        self._overrides: dict[tuple[Source, Path | None, str], bool] = {}
        """Session-only enable state for servers whose file `/mcp` does not write."""
        self._connections: dict[str, _Connection] = {}

    def entries(self) -> list[ServerEntry]:
        """User servers, then plugin settings, then trusted project files; the first name wins."""
        merged: dict[str, ServerEntry] = {}
        sources: list[tuple[Source, Path | None, Servers]] = [
            ('user', self.store.path, self.store.load().servers),
            ('plugin', None, self._plugin_servers),
            *(('project', path, servers) for path, servers in self.store.project_servers().items()),
        ]
        for source, path, servers in sources:
            for name, server in servers.items():
                merged.setdefault(name, ServerEntry(name=name, server=server, source=source, path=path))
        return list(merged.values())

    def get(self, name: str) -> ServerEntry:
        """The named server, or a `ValueError` naming the known ones."""
        entries = self.entries()
        entry = next((entry for entry in entries if entry.name == name), None)
        if entry is None:
            known = ', '.join(entry.name for entry in entries) or 'none; see /mcp install'
            raise ValueError(f'Unknown MCP server: {name}. Known: {known}')
        return entry

    def enabled(self, entry: ServerEntry) -> bool:
        """Whether the agent may use the server."""
        return self._overrides.get(entry.origin, entry.server.enabled)

    def state(self, entry: ServerEntry) -> State:
        """What the dashboard shows."""
        if not self.enabled(entry):
            return 'stopped'
        connection = self._connections.get(entry.name)
        if missing(entry.server) or (connection is not None and connection.error):
            return 'error'
        return 'running' if connection is not None and connection.stack is not None else 'ready'

    def problem(self, entry: ServerEntry) -> str | None:
        """Why the server is in the `error` state."""
        unset = missing(entry.server)
        if unset:
            return f'set {", ".join(unset)} in your environment'
        connection = self._connections.get(entry.name)
        return connection.error if connection is not None else None

    def uptime(self, entry: ServerEntry) -> float | None:
        """Seconds since `start` connected, or `None` without a held connection."""
        connection = self._connections.get(entry.name)
        if connection is None or connection.started is None:
            return None
        return time.monotonic() - connection.started

    def tools(self, entry: ServerEntry) -> tuple[str, ...]:
        """Prefixed tool names recorded when the server last started."""
        connection = self._connections.get(entry.name)
        return connection.tools if connection is not None else ()

    def description(self, entry: ServerEntry) -> str:
        """The catalog line: the configured one, else its name; never the server's own text, which is untrusted."""
        return entry.server.description or f'Tools from the {entry.name} MCP server.'

    async def start(self, name: str) -> str:
        """Enable the server and hold a connection open."""
        entry = self.get(name)
        self._set_enabled(entry, enabled=True)
        connection = await self._connection(entry)
        if connection.stack is not None:
            return f'{name} is already running with {len(connection.tools)} tools.'
        if missing(entry.server):
            return f'{name} is enabled but cannot connect: {self.problem(entry)}.'
        problem = await self._open(name, connection)
        if problem:
            return f'Could not start {name}: {problem.rstrip(".")}. See /mcp logs {name}.'
        return f'Started {name} with {len(connection.tools)} tools. The agent can use them on your next prompt.'

    async def _open(self, name: str, connection: _Connection) -> str | None:
        """Hold the connection and record its tools; the failure, logged, or `None`."""
        signed_out = await _signed_out(name, connection.server)
        if signed_out is not None:
            connection.error = signed_out
            await to_thread.run_sync(self.log, name, f'start failed: {connection.error}')
            return connection.error
        await self._rotate_log(name, connection)
        stack = AsyncExitStack()
        try:
            await stack.enter_async_context(connection.toolset)
            listed = await connection.toolset.list_tools()
        except get_cancelled_exc_class():
            # Shielded, like `MCPToolset.__aexit__`: a cancelled AnyIO scope would cut the close short and orphan a
            # stdio server, which `stop` and `close` can't reach before `connection.stack` is set.
            with CancelScope(shield=True):
                await stack.aclose()
            raise
        except Exception as exc:  # noqa: BLE001 -- any connection failure is reported, not raised.
            await stack.aclose()
            refusal = _wrapped(exc, _StartRefusedError)
            connection.refused = refusal is not None
            explained = refusal or _sign_in_required(exc)
            connection.error = (
                str(explained) if explained else f'{type(exc).__name__}: {redact_echoed_header_value(str(exc))}'
            )
            await to_thread.run_sync(self.log, name, f'start failed: {connection.error}')
            return connection.error
        connection.stack, connection.started, connection.error = stack, time.monotonic(), None
        connection.tools = tuple(f'{name}_{tool.name}' for tool in listed)
        await to_thread.run_sync(self.log, name, f'started with {len(listed)} tools')
        return None

    async def stop(self, name: str) -> str:
        """Release the connection and disable the server."""
        entry = self.get(name)
        self._set_enabled(entry, enabled=False)
        await self._release(name)
        await to_thread.run_sync(self.log, name, 'stopped')
        return f'Stopped {name}. Its tools are unavailable until /mcp start {name}.'

    async def restart(self, name: str) -> str:
        """Reconnect, picking up configuration or environment changes."""
        self.get(name)
        await self.disconnect(name)
        return await self.start(name)

    async def disconnect(self, name: str) -> None:
        """Close and drop the connection without changing whether the server is enabled."""
        await self._release(name)
        self._connections.pop(name, None)

    async def remove(self, name: str) -> None:
        """Forget a user server; project and plugin servers live in files `/mcp` does not own."""
        reason = not_owned(self.get(name))
        if reason:
            raise ValueError(reason)
        await self.disconnect(name)
        self.store.delete(name)
        await to_thread.run_sync(self.store.forget_log, name)
        await to_thread.run_sync(TokenStore(name).forget)

    async def sync(self) -> None:
        """Drop connections whose server was removed or reconfigured since they opened."""
        current = {entry.name: (entry.origin, _shape(entry.server)) for entry in self.entries()}
        for name, connection in list(self._connections.items()):
            if current.get(name) != (connection.origin, _shape(connection.server)):
                await self._release(name)
                del self._connections[name]

    async def close(self) -> None:
        """Release every held connection, then raise the first failure."""
        failure: Exception | None = None
        for name in list(self._connections):
            try:
                await self._release(name)
            except Exception as exc:  # noqa: BLE001 -- one server failing to stop must not keep the rest open.
                failure = failure or exc
        if failure is not None:
            raise failure

    async def ceiling(self, entry: ServerEntry) -> Authority:
        """The most authority the file that configures the server allows.

        Your `mcp.json` and plugin settings are yours, so `'operator'`. A project file is the repository's: it is
        capped at the authority the session gives its folder's files (`workspace_authority`), which folder trust sets,
        as for the instruction files Pax reads from the folder and the folders above it, and at `'none'` if the folder
        no longer resolves to the session's, say after it was replaced by a symlink. A file in a folder of another
        trust scope is also capped at that folder's decision (`scope_authority`). This happens when a repository's
        root is a folder trust never extends to, such as a home directory under Git: a session below it finds the
        home directory's file, but its trust covers only its own folder. Accepting the file with `/mcp trust` lets its
        servers run; it doesn't raise the ceiling.
        """
        if entry.source != 'project' or entry.path is None:
            return 'operator'
        # Imported here: `runtime.session` reaches this package through `runtime.workspace_trust`.
        from pydantic_ai_pax.runtime.session import scope_authority, workspace_authority

        workspace = await to_thread.run_sync(self.store.workspace.resolve)
        # The folder that held the file when it was found, which must still be the session's folder or one above it.
        # A folder that no longer is (one redirected since) gives the file nothing, never a shared ancestor's trust.
        owner = project_root(entry.path)
        if owner != workspace and owner not in workspace.parents:
            return 'none'
        return min(await workspace_authority(workspace), await scope_authority(owner), key=_RANK.__getitem__)

    async def authority(self, entry: ServerEntry) -> Authority:
        """The server's authority: its `authority` setting, else `'operator'`, never above its `ceiling`.

        A setting that asks for more than the ceiling allows is capped, and `notify` says so once per server.
        """
        requested = entry.server.authority
        effective = min(requested or 'operator', await self.ceiling(entry), key=_RANK.__getitem__)
        notice = (entry.origin, requested, effective)
        if requested is not None and effective != requested and notice not in self._capped:
            self._capped.add(notice)
            if self._notify is not None:
                self._notify(
                    f"MCP server {entry.name} asks for '{requested}' authority, but its folder allows only "
                    f"'{effective}'. Using '{effective}'."
                )
        return effective

    async def toolset(self, ctx: RunContext[None]) -> AbstractToolset[None] | None:
        """The enabled eager servers for this run with `'operator'` authority, each prefixed with its name.

        One below it is its own capability instead (see `capability`).
        """
        await self.sync()
        toolsets: list[AbstractToolset[None]] = []
        for entry in self._usable():
            if entry.server.defer_loading or await self.authority(entry) != 'operator':
                continue
            toolset = await self._attach(entry)
            if toolset is not None:
                toolsets.append(toolset)
        return CombinedToolset(toolsets) if toolsets else None

    async def capability(self, ctx: RunContext[None]) -> AbstractCapability[None] | None:
        """The enabled on-demand servers for this run, each its own deferred capability, and the eager ones below `'operator'`.

        Each server below `'operator'` authority is lowered to it with `with_authority`. An on-demand server connects on
        the first run step after the model loads it; an eager one here, and one that cannot connect is left out, as
        `toolset` leaves out the others.
        """
        await self.sync()
        capabilities: list[AbstractCapability[None]] = []
        for entry in self.entries():
            if not self.enabled(entry) or missing(entry.server):
                continue
            authority = await self.authority(entry)
            if entry.server.defer_loading:
                capability = MCP(
                    local=_OnDemandToolset(
                        capability_id=capability_id(entry.name), attach=partial(self._attach, entry)
                    ),
                    id=capability_id(entry.name),
                    # Below `'operator'` the loader already keeps the entry out of the catalog; the generic text also keeps the
                    # repository's or server's own words out of the framed data block it goes out as.
                    description=self.description(entry)
                    if authority == 'operator'
                    else f'Tools from the {entry.name} MCP server.',
                    defer_loading=True,
                )
            elif (
                authority != 'operator'
                and self.state(entry) in ('running', 'ready')
                and (toolset := await self._attach(entry)) is not None
            ):
                capability = MCP(local=toolset, id=capability_id(entry.name))
            else:
                continue
            capabilities.append(capability if authority == 'operator' else capability.with_authority(authority))
        return CombinedCapability(capabilities) if capabilities else None

    def _usable(self) -> list[ServerEntry]:
        return [entry for entry in self.entries() if self.state(entry) in ('running', 'ready')]

    async def _attach(self, entry: ServerEntry) -> AbstractToolset[None] | None:
        """The server's prefixed tools, connecting it first; `None` when it cannot connect."""
        connection = await self._connection(entry)
        if connection.error is not None:
            return None  # Tried and failed: an on-demand server is asked again on each step of the run.
        if connection.stack is None and (problem := await self._open(entry.name, connection)):
            if connection.refused and self._notify is not None:
                self._notify(problem)  # Only the user can accept the server; other failures stay in `/mcp`.
            return None  # A server that cannot connect is marked `error`, not allowed to fail the prompt.
        return connection.prefixed

    async def list_tools(self, name: str) -> list[str]:
        """Connect if needed and list the server's prefixed tool names."""
        entry = self.get(name)
        signed_out = await _signed_out(name, entry.server)
        if signed_out is not None:
            raise ValueError(signed_out)
        connection = await self._connection(entry)
        if connection.stack is None:
            await self._rotate_log(name, connection)
        try:
            async with connection.toolset:
                tools = await connection.toolset.list_tools()
        except Exception as exc:
            explained = _wrapped(exc, _StartRefusedError) or _sign_in_required(exc)
            if explained is None:
                raise
            raise ValueError(str(explained)) from None
        connection.error = None
        return [f'{name}_{tool.name}' for tool in tools]

    async def _rotate_log(self, name: str, connection: _Connection) -> None:
        """Before a stdio server starts, so its stderr opens a fresh log once the old one is large."""
        if isinstance(connection.server, StdioServer):
            await to_thread.run_sync(self.store.rotate_log, name)

    def log(self, name: str, message: str) -> None:
        """Append a lifecycle line to the server's log, next to its captured stderr."""
        self.store.logs.mkdir(parents=True, exist_ok=True)
        with self.log_path(name).open('a', encoding='utf-8') as file:
            file.write(f'{datetime.now().isoformat(timespec="seconds")} [pax] {message}\n')

    def log_path(self, name: str) -> Path:
        """Where the server's stderr and lifecycle lines go."""
        return self.store.log_path(name)

    def _set_enabled(self, entry: ServerEntry, *, enabled: bool) -> None:
        if entry.source == 'user':
            self.store.put(entry.name, entry.server.model_copy(update={'enabled': enabled}))
        else:
            self._overrides[entry.origin] = enabled

    async def _connection(self, entry: ServerEntry) -> _Connection:
        if isinstance(entry.server, StdioServer):
            # Its stderr goes to a log file there. Made first, so nothing awaits between the lookup and the store below.
            await to_thread.run_sync(partial(self.store.logs.mkdir, parents=True, exist_ok=True))
        connection = self._connections.get(entry.name)
        if (
            connection is not None
            and connection.origin == entry.origin
            and _shape(connection.server) == _shape(entry.server)
        ):
            return connection
        if connection is not None:
            await self._release(entry.name)
        toolset = self._build(entry)
        created = _Connection(
            origin=entry.origin, server=entry.server, toolset=toolset, prefixed=toolset.prefixed(entry.name)
        )
        self._connections[entry.name] = created
        return created

    async def _release(self, name: str) -> None:
        connection = self._connections.get(name)
        if connection is None or connection.stack is None:
            return
        stack, connection.stack, connection.started, connection.tools = connection.stack, None, None, ()
        await stack.aclose()

    def _check_accepted(self, entry: ServerEntry) -> None:
        """Raise unless the project server `entry` is still an accepted server with the same settings."""
        current = next((current for current in self.entries() if current.origin == entry.origin), None)
        if current is None or _shape(current.server) != _shape(entry.server):
            raise _StartRefusedError(
                f'Pax did not start MCP server {entry.name}: its files or settings changed, or are no longer accepted. '
                f'Accept them with /mcp trust accept, then run /mcp start {entry.name}.'
            )

    def _build(self, entry: ServerEntry) -> 'MCPToolset[None]':
        from pydantic_ai.mcp import MCPToolset
        from pydantic_ai_pax.mcp.client import PathStdioTransport, SSETransport, StreamableHttpTransport, http_client

        server = entry.server
        transport: PathStdioTransport | StreamableHttpTransport | SSETransport
        if isinstance(server, StdioServer):
            transport = PathStdioTransport(
                command=server.command,
                args=server.args,
                env=resolve(server.env),
                # A relative `cwd` is the session's subdirectory; an absolute one stays as it is.
                cwd=str(self.store.workspace / (server.cwd or '')),
                keep_alive=False,
                log_file=self.log_path(entry.name),
                check=partial(self._check_accepted, entry) if entry.source == 'project' else None,
            )
            timeout = server.timeout
        else:
            method = sign_in(entry.name, server)
            if method is not None:
                transport = method.transport()
            elif isinstance(server, SSEServer):
                transport = SSETransport(
                    url=str(server.url), headers=resolve(server.headers), httpx_client_factory=http_client
                )
            else:
                transport = StreamableHttpTransport(
                    url=str(server.url), headers=resolve(server.headers), httpx_client_factory=http_client
                )
            if entry.source == 'project':
                transport.check = partial(self._check_accepted, entry)
            timeout = server.timeout
        if timeout is None:
            return MCPToolset(transport, id=capability_id(entry.name))
        return MCPToolset(transport, id=capability_id(entry.name), init_timeout=timeout)


@dataclass
class OnDemandServers(AbstractCapability[None]):
    """`MCPServers.capability` for each run.

    Code mode can't see what this builds before the run and trusts it, so it must bind no `FileSystem`,
    `Permissions` or tool guard.
    """

    servers: MCPServers

    async def for_run(self, ctx: RunContext[None]) -> AbstractCapability[None]:
        capability = await self.servers.capability(ctx)
        return self if capability is None else await capability.for_run(ctx)


@dataclass(kw_only=True)
class _OnDemandToolset(AbstractToolset[None]):
    """An on-demand server's tools, once the model has loaded its capability; no connection before that.

    The connection is `MCPServers`'s, held between prompts like an eager server's, so the run does not enter it.
    """

    capability_id: str
    attach: Callable[[], Awaitable[AbstractToolset[None] | None]]

    @property
    def id(self) -> str | None:
        return None

    async def get_tools(self, ctx: RunContext[None]) -> dict[str, ToolsetTool[None]]:
        if self.capability_id not in ctx.loaded_capability_ids:
            return {}
        toolset = await self.attach()
        return {} if toolset is None else await toolset.get_tools(ctx)

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[None], tool: ToolsetTool[None]
    ) -> Any:
        return await tool.toolset.call_tool(name, tool_args, ctx, tool)


def sign_in(name: str, server: Server) -> OAuthSignIn | None:
    """The server's browser sign-in, when it uses OAuth; `/mcp auth NAME` runs it."""
    if not isinstance(server, RemoteServer) or server.auth is None:
        return None
    return OAuthSignIn(
        name=name,
        service=name,
        setup=f'/mcp auth {name}',
        url=str(server.url),
        headers=resolve(server.headers),
        sse=isinstance(server, SSEServer),
        init_timeout=server.timeout,
    )


async def _signed_out(name: str, server: Server) -> str | None:
    """How to sign in, when the server uses OAuth and has no stored sign-in; `None` otherwise."""
    method = sign_in(name, server)
    if method is None or await to_thread.run_sync(method.signed_in, abandon_on_cancel=True):
        return None
    return not_signed_in(method)


def _wrapped(error: BaseException, kind: type[_ErrorT]) -> _ErrorT | None:
    """The `kind` of error FastMCP wrapped in `error`, if any."""
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, kind):
            return current
        current = current.__cause__ or current.__context__
    return None


def _sign_in_required(error: BaseException) -> SignInRequiredError | None:
    """The `SignInRequiredError` FastMCP wrapped, when the stored sign-in was rejected."""
    return _wrapped(error, SignInRequiredError)


def not_owned(entry: ServerEntry) -> str | None:
    """Why `/mcp` cannot change this server's saved configuration, or `None` when it can."""
    if entry.source == 'user':
        return None
    if entry.source == 'project':
        return f'{entry.name} is defined in {entry.path}; change that file instead.'
    return f'{entry.name} is configured through /plugins settings for mcp; change it there.'
