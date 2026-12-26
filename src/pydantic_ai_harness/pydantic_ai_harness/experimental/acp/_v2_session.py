"""ACP v2 per-session value types: client protocol, session setup, and live state."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Hashable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Generic, Protocol, TypeAlias

import anyio
from acp.experimental.v2 import schema as v2_schema

from pydantic_ai.messages import ModelMessage
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness.experimental.acp._session import ACPSessionConfig

if TYPE_CHECKING:
    # `_v2_content` imports this module at runtime.
    from pydantic_ai_harness.experimental.acp._v2_content import V2PromptContentBlock

# A single MCP server configuration in any of the transports ACP v2 carries.
V2McpServer: TypeAlias = (
    v2_schema.HttpMcpServer | v2_schema.AcpMcpServer | v2_schema.StdioMcpServer | v2_schema.OtherMcpServer
)

# MCP server configuration list, as carried by ACP v2 session methods.
V2McpServers: TypeAlias = list[V2McpServer] | None

# Outbound permission subject variants accepted by ACP v2 `session/request_permission`.
V2PermissionSubject: TypeAlias = (
    v2_schema.ToolCallPermissionSubjectVariant
    | v2_schema.CommandPermissionSubjectVariant
    | v2_schema.OtherPermissionSubject
)

# Current-state snapshot notifications carried by ACP v2 `state_update`.
V2SessionStateUpdate: TypeAlias = (
    v2_schema.IdleSessionStateUpdate | v2_schema.RunningSessionStateUpdate | v2_schema.RequiresActionSessionStateUpdate
)


class ACPv2Client(Protocol):
    """Outbound ACP v2 client surface used by `PydanticAIACPv2Agent`.

    Structurally satisfied by `acp.experimental.v2.AgentSideConnection` and by in-memory test clients.
    """

    # Structural protocol; implemented by concrete v2 connections and test clients.
    def session_update(
        self, session_id: str, update: v2_schema.SessionUpdate
    ) -> Awaitable[None]: ...  # pragma: no cover

    # Structural protocol; implemented by concrete v2 connections and test clients.
    def request_permission(
        self,
        session_id: str,
        title: str,
        options: list[v2_schema.PermissionOption],
        description: str | None = None,
        subject: V2PermissionSubject | None = None,
    ) -> Awaitable[v2_schema.RequestPermissionResponse]: ...  # pragma: no cover


@dataclass(frozen=True, kw_only=True)
class ACPv2Session:
    """The setup an ACP v2 client provides when it starts or resumes a session.

    Passed to `PydanticAIACPv2Agent`'s `session_config` factory so an embedder can derive per-session
    run configuration from the workspace `cwd`, `mcp_servers`, and `client_capabilities`.
    """

    cwd: str
    mcp_servers: list[V2McpServer]
    client_capabilities: v2_schema.ClientCapabilities | None
    client: ACPv2Client
    session_id: str


class V2SessionConfigFunc(Protocol[AgentDepsT]):
    """Factory mapping an ACP v2 session's setup to its run configuration; may be sync or async."""

    # Structural protocol; implemented by session_config callables.
    def __call__(
        self, session: ACPv2Session, /
    ) -> ACPSessionConfig[AgentDepsT] | Awaitable[ACPSessionConfig[AgentDepsT]]: ...  # pragma: no cover


@dataclass(kw_only=True)
class V2SessionState(Generic[AgentDepsT]):
    """All per-session adapter state for ACP v2."""

    session_id: str
    config: ACPSessionConfig[AgentDepsT]
    cwd: str
    history: list[ModelMessage] = field(default_factory=list[ModelMessage])
    transcript: list[v2_schema.SessionUpdate] = field(default_factory=list[v2_schema.SessionUpdate])
    # Live updates emitted by the currently running turn so `session/resume(replay_from=start)`
    # replays in-flight tool calls and chunks before any subsequent live patch.
    active_turn_updates: list[v2_schema.SessionUpdate] = field(default_factory=list[v2_schema.SessionUpdate])
    model: str | None = None
    lock: anyio.Lock = field(default_factory=lambda: anyio.Lock(fast_acquire=True))
    queued_turns: dict[asyncio.Task[None], int] = field(default_factory=dict[asyncio.Task[None], int])
    """Turns that have not ended, the running one included, with the size of each one's prompt in bytes."""
    unechoed_prompts: dict[str, list[V2PromptContentBlock]] = field(
        default_factory=dict[str, 'list[V2PromptContentBlock]']
    )
    """Accepted prompts not yet echoed to the client, by message ID."""
    idempotency_keys: dict[str, str] = field(default_factory=dict[str, str])
    always_allow: set[Hashable] = field(default_factory=set[Hashable])
    always_reject: set[Hashable] = field(default_factory=set[Hashable])
    config_generation: int = 0
    current_state: V2SessionStateUpdate = field(default_factory=v2_schema.IdleSessionStateUpdate)
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
