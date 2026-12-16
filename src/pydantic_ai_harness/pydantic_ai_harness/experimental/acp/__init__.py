"""Expose a Pydantic AI agent over the Agent Client Protocol (ACP).

ACP lets terminal UIs and editors (such as Zed and Toad) drive a coding agent over stdio
JSON-RPC. [`PydanticAIACPAgent`][pydantic_ai_harness.experimental.acp.PydanticAIACPAgent] adapts a
Pydantic AI [`Agent`][pydantic_ai.Agent] to that interface, and
[`run_acp_stdio`][pydantic_ai_harness.experimental.acp.run_acp_stdio] serves it over stdio.
"""

from pydantic_ai_harness._warn import warn_class_renamed
from pydantic_ai_harness.experimental._warn import warn_experimental
from pydantic_ai_harness.experimental.acp._adapter import PydanticAIACPAgent
from pydantic_ai_harness.experimental.acp._client_toolsets import (
    ACPFileSystemToolset,
    ACPTerminalToolset,
    acp_filesystem,
    acp_terminal,
)
from pydantic_ai_harness.experimental.acp._permission import ToolCallPermission, default_permission_scope
from pydantic_ai_harness.experimental.acp._presentation import (
    ToolCallPresentation,
    chain_presenters,
    default_coding_presenter,
)
from pydantic_ai_harness.experimental.acp._server import (
    ACPRouter,
    create_acp_router,
    run_acp_stdio,
    run_acp_stdio_sync,
)
from pydantic_ai_harness.experimental.acp._session import ACPSession, ACPSessionConfig, McpServer
from pydantic_ai_harness.experimental.acp._store import InMemorySessionStore, SessionStore, StoredSession
from pydantic_ai_harness.experimental.acp._v2_adapter import PydanticAIACPv2Agent
from pydantic_ai_harness.experimental.acp._v2_session import ACPv2Client, ACPv2Session, V2McpServer

warn_experimental('acp')

__all__ = [
    'ACPFileSystemToolset',
    'ACPRouter',
    'ACPSession',
    'ACPSessionConfig',
    'ACPTerminalToolset',
    'ACPv2Client',
    'ACPv2Session',
    'InMemorySessionStore',
    'McpServer',
    'PydanticAIACPAgent',
    'PydanticAIACPv2Agent',
    'SessionStore',
    'StoredSession',
    'ToolCallPermission',
    'ToolCallPresentation',
    'V2McpServer',
    'acp_filesystem',
    'acp_terminal',
    'chain_presenters',
    'create_acp_router',
    'default_coding_presenter',
    'default_permission_scope',
    'run_acp_stdio',
    'run_acp_stdio_sync',
]

_RENAMED = {
    'AcpFileSystemToolset': ACPFileSystemToolset,
    'AcpSession': ACPSession,
    'AcpSessionConfig': ACPSessionConfig,
    'AcpTerminalToolset': ACPTerminalToolset,
}


def __getattr__(name: str) -> object:
    renamed = _RENAMED.get(name)
    if renamed is not None:
        warn_class_renamed(name, renamed.__name__, __name__)
        return renamed
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
