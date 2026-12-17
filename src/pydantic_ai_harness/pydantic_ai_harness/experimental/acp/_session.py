"""Per-session value types: the client's session setup, its run configuration, and live state."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Generic, Protocol, TypeAlias

import anyio
from acp import Client, RequestError, schema

from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.workspaces import WorkspaceBackend, WorkspaceRef

# A single MCP server configuration, in any of the transports ACP carries.
McpServer: TypeAlias = schema.HttpMcpServer | schema.SseMcpServer | schema.AcpMcpServer | schema.McpServerStdio

# MCP server configuration list, as carried by ACP session methods (matches `acp.Agent`).
McpServers: TypeAlias = list[McpServer] | None

# A single `session/update` payload, as accepted by the client's `session_update`. The adapter
# records these per session (the client-visible transcript) so `session/load` can replay them.
SessionUpdate: TypeAlias = (
    schema.UserMessageChunk
    | schema.AgentMessageChunk
    | schema.AgentThoughtChunk
    | schema.ToolCallStart
    | schema.ToolCallProgress
    | schema.AgentPlanUpdate
    | schema.AvailableCommandsUpdate
    | schema.CurrentModeUpdate
    | schema.ConfigOptionUpdate
    | schema.SessionInfoUpdate
    | schema.UsageUpdate
)


@dataclass(frozen=True, kw_only=True)
class ACPSession:
    """The setup an ACP client provides when it starts a session.

    Passed to the adapter's `session_config` factory so an embedder can derive per-session run
    configuration from the workspace the client opened -- for example rooting the agent's
    dependencies at `cwd` or turning the client-provided `mcp_servers` into toolsets.
    `client_capabilities` is whatever the client advertised during `initialize` (for example
    filesystem or terminal support).

    `client` and `session_id` are the live connection handle for this session: pass them to a
    client-backed toolset (see [`acp_filesystem`][pydantic_ai_harness.experimental.acp.acp_filesystem]) to
    route the agent's I/O through the editor rather than local disk.
    """

    cwd: str
    mcp_servers: list[McpServer]
    client_capabilities: schema.ClientCapabilities | None
    client: Client
    session_id: str


@dataclass(frozen=True, kw_only=True)
class ACPSessionConfig(Generic[AgentDepsT]):
    """Per-session run configuration returned by a `session_config` factory.

    `deps`, `capabilities`, `toolsets`, and `workspace` are applied to every agent run in that session,
    mirroring `Agent.run(..., deps=..., capabilities=..., toolsets=..., workspace=...)`. Capabilities
    and toolsets are added to the agent's own rather than replacing them. `deps` is required; pass
    `deps=None` for an agent with no dependencies.

    Configure session behavior through `capabilities`; reserve `toolsets` for bare toolsets such
    as MCP servers or directly constructed `ACPFileSystemToolset` instances. A capability contributes its tools
    along with its hooks, instructions, and event ownership, whereas reaching past it for its
    toolset alone drops the rest -- and a
    [`CapabilityEvent`][pydantic_ai.messages.CapabilityEvent] its tools emit then has no owning
    capability to be attributed to, which is an error.

    The session owns the workspace backend's lifecycle; the adapter does not tear it down.
    """

    deps: AgentDepsT
    capabilities: Sequence[AbstractCapability[AgentDepsT]] | None = None
    toolsets: Sequence[AbstractToolset[AgentDepsT]] | None = None
    workspace: WorkspaceBackend | WorkspaceRef | None = None


# A `Protocol` rather than a `Callable` alias so it stays subscriptable (`SessionConfigFunc[MyDeps]`)
# and evaluable by `typing.get_type_hints` in the public constructor's annotations.
class SessionConfigFunc(Protocol[AgentDepsT]):
    """Factory mapping an ACP session's setup to its run configuration; may be sync or async.

    Any callable taking the client's `ACPSession` and returning an `ACPSessionConfig` (or an
    awaitable of one) satisfies it.
    """

    # `session` is positional-only (`/`) so any callable taking one `ACPSession` satisfies the
    # protocol regardless of how it names the parameter -- matching a plain `Callable` alias.
    def __call__(
        self, session: ACPSession, /
    ) -> (
        ACPSessionConfig[AgentDepsT] | Awaitable[ACPSessionConfig[AgentDepsT]]
    ): ...  # pragma: no cover - structural protocol; the body never runs


@dataclass(kw_only=True)
class SessionState(Generic[AgentDepsT]):
    """All per-session adapter state; `new_session`/`load_session` create one, `close_session` removes it."""

    session_id: str
    config: ACPSessionConfig[AgentDepsT]
    cwd: str
    history: list[ModelMessage] = field(default_factory=list[ModelMessage])
    transcript: list[SessionUpdate] = field(default_factory=list[SessionUpdate])
    # The model the client selected for this session via the `model` config option, or `None` to
    # use the agent's own model. Applied as a per-run override so the shared agent is never mutated.
    model: str | None = None
    lock: anyio.Lock = field(default_factory=lambda: anyio.Lock(fast_acquire=True))
    active_turn: asyncio.Task[schema.PromptResponse] | None = None
    cancel_requested: bool = False
    always_allow: set[Hashable] = field(default_factory=set[Hashable])
    always_reject: set[Hashable] = field(default_factory=set[Hashable])


class V2UnsupportedV1Client(Client):
    """Sentinel v1 `Client` placed on a bridged `ACPSession` when a v2 client negotiates `run_acp_stdio`."""

    def _unsupported(self) -> RuntimeError:
        return RuntimeError('ACP v1 client methods are unavailable on an ACP v2 connection')

    def on_connect(self, conn: object) -> None:
        return None

    async def session_update(self, session_id: str, update: object, **kwargs: object) -> None:
        raise self._unsupported()

    async def request_permission(
        self,
        session_id: str,
        tool_call: schema.ToolCallUpdate,
        options: list[schema.PermissionOption],
        **kwargs: object,
    ) -> schema.RequestPermissionResponse:
        raise self._unsupported()

    async def read_text_file(
        self, session_id: str, path: str, line: int | None = None, limit: int | None = None, **kwargs: object
    ) -> schema.ReadTextFileResponse:
        raise self._unsupported()

    async def write_text_file(
        self, session_id: str, path: str, content: str, **kwargs: object
    ) -> schema.WriteTextFileResponse | None:
        raise self._unsupported()

    async def create_terminal(
        self,
        session_id: str,
        command: str,
        args: list[str] | None = None,
        env: list[schema.EnvVariable] | None = None,
        cwd: str | None = None,
        output_byte_limit: int | None = None,
        **kwargs: object,
    ) -> schema.CreateTerminalResponse:
        raise self._unsupported()

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> schema.WaitForTerminalExitResponse:
        raise self._unsupported()

    async def terminal_output(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> schema.TerminalOutputResponse:
        raise self._unsupported()

    async def kill_terminal(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> schema.KillTerminalResponse | None:
        raise self._unsupported()

    async def release_terminal(
        self, session_id: str, terminal_id: str, **kwargs: object
    ) -> schema.ReleaseTerminalResponse | None:
        raise self._unsupported()

    async def create_elicitation(
        self, message: str, mode: schema.ElicitationMode, **kwargs: object
    ) -> schema.CreateElicitationResponse:
        raise self._unsupported()

    async def complete_elicitation(self, elicitation_id: str, **kwargs: object) -> None:
        raise self._unsupported()

    async def mcp_message(
        self,
        server_id: str,
        request_id: str,
        method: str,
        params: dict[str, object] | None = None,
        session_id: str | None = None,
        tool_call_id: str | None = None,
        **kwargs: object,
    ) -> schema.MessageMcpResponse:
        raise self._unsupported()

    async def auth_status_update(
        self,
        state: str,
        accounts: list[schema.AuthAccount] | None = None,
        **kwargs: object,
    ) -> None:
        raise self._unsupported()

    async def ext_method(self, method: str, params: dict[str, object]) -> dict[str, object]:
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict[str, object]) -> None:
        return None
