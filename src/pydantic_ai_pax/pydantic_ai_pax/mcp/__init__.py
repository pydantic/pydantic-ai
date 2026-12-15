"""Connect MCP servers and manage them with /mcp.

The built-in `mcp` plugin: `/mcp` manages MCP servers the way Code Puppy's `/mcp` does.

Servers live in `mcp.json` in the Pax config folder, written by the `/mcp install` and `/mcp edit` form.
A repository's `.pax/mcp_servers.json` (with `.clai/mcp_servers.json` fallback) and Claude Code-style `.mcp.json` load after `/mcp trust accept`. Servers given as plugin
settings (`/plugins add mcp pydantic_ai_pax.mcp JSON`) still load, read-only.
"""

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Self

from pydantic_ai.capabilities import AgentCapability, Toolset
from pydantic_ai.toolsets import DynamicToolset
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.mcp.command import HELP, MCPCommand
from pydantic_ai_pax.mcp.form import EXAMPLES, ServerForm, edit_form, edit_in_editor, install_form, run_form
from pydantic_ai_pax.mcp.menu import ServersSource, servers_menu
from pydantic_ai_pax.mcp.runtime import MCPServers, OnDemandServers, ServerEntry, State
from pydantic_ai_pax.mcp.settings import (
    OAUTH_TIMEOUT,
    HTTPServer,
    MCPSettings,
    RemoteServer,
    Server,
    ServerSettings,
    SSEServer,
    StdioServer,
)
from pydantic_ai_pax.mcp.store import CLAUDE_MCP_FILE, PROJECT_MCP_FILE, PROJECT_MCP_FILES, MCPStore, UserFile
from pydantic_ai_pax.mcp.tokens import OAuthSignIn, TokenStore
from pydantic_ai_pax.plugins import Plugin, PluginHost, SessionEnd
from pydantic_ai_pax.ui.rendering import theme

if TYPE_CHECKING:
    from pydantic_ai_pax.mcp.client import SignIn, http_client

__all__ = [
    'CLAUDE_MCP_FILE',
    'EXAMPLES',
    'HELP',
    'OAUTH_TIMEOUT',
    'PROJECT_MCP_FILE',
    'PROJECT_MCP_FILES',
    'HTTPServer',
    'MCPCommand',
    'MCPPlugin',
    'MCPServers',
    'MCPSettings',
    'MCPStore',
    'OAuthSignIn',
    'RemoteServer',
    'SSEServer',
    'Server',
    'ServerEntry',
    'ServerForm',
    'ServerSettings',
    'ServersSource',
    'SignIn',
    'State',
    'StdioServer',
    'TokenStore',
    'UserFile',
    'edit_form',
    'edit_in_editor',
    'http_client',
    'install_form',
    'run_form',
    'servers_menu',
]


def __getattr__(name: str) -> object:
    # FastMCP loads the MCP SDK, so it is imported on first use, not when this plugin loads at startup.
    if name in ('SignIn', 'http_client'):
        from pydantic_ai_pax.mcp import client

        return getattr(client, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


DEFER_LOADING_FEATURE = 'mcp-defer-loading'
"""The feature saved plugin-settings servers need when they use `defer_loading` or `description`."""

AUTHORITY_FEATURE = 'mcp-authority'
"""The feature saved plugin-settings servers need when they set `authority`."""


def _requires(settings: MCPSettings) -> dict[str, list[str]]:
    """Tag servers saved with the on-demand keys: a build without them drops the servers instead of failing.

    `host.save_settings` writes `defer_loading`, `description` and `authority` for every server, so a non-empty
    save is tagged with both features and only an empty `servers` stays untagged.
    """
    features = [
        feature
        for feature, keys in (
            (DEFER_LOADING_FEATURE, {'defer_loading', 'description'}),
            (AUTHORITY_FEATURE, {'authority'}),
        )
        if any(keys & server.model_fields_set for server in settings.servers.values())
    ]
    return {'servers': features} if features else {}


class MCPPlugin(Plugin[MCPSettings]):
    """Offer enabled servers to every run; nothing connects until a run, a load, or `/mcp start`."""

    @classmethod
    def from_host(cls, host: PluginHost[None]) -> Self:
        return cls(host, host.settings(MCPSettings, requires=_requires))

    def __init__(self, host: PluginHost[None], settings: MCPSettings, *, store: MCPStore | None = None) -> None:
        """`store` defaults to the user's `mcp.json`, with the session's project files; tests pass their own."""
        super().__init__(host, settings)
        self.servers = MCPServers(store or MCPStore(workspace=host.directory), settings.servers, notify=self._notify)

    def _notify(self, notice: str) -> None:
        self.host.console.print(notice, markup=False, style=theme.color(theme.WARNING))

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return (
            Toolset(DynamicToolset(self.servers.toolset, per_run_step=False)),
            OnDemandServers(self.servers),
        )

    def get_commands(self) -> Sequence[Command]:
        command = MCPCommand(servers=self.servers, history=lambda: self.host.conversation.messages)
        return (
            Command(
                name='mcp',
                description='Manage MCP servers: install, start, stop, status, logs, and more (/mcp help).',
                handler=command,
                complete=command.complete,
                menu=partial(servers_menu, command),
            ),
        )

    async def on_session_end(self, event: SessionEnd) -> None:
        await self.servers.close()
