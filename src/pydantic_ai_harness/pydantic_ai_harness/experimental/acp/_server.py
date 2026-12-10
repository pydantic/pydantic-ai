"""Entry points for serving a Pydantic AI agent over ACP (dual-stack v1/v2)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

import anyio
from acp import Client, RequestError, schema
from acp.agent.connection import AgentSideConnection as V1AgentSideConnection
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2.agent import AgentSideConnection as V2AgentSideConnection

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.models import KnownModelName, Model
from pydantic_ai.output import OutputDataT
from pydantic_ai.tools import AgentDepsT
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.experimental.acp._adapter import PydanticAIACPAgent
from pydantic_ai_harness.experimental.acp._common import DEFAULT_VERSION
from pydantic_ai_harness.experimental.acp._permission import PermissionPolicy
from pydantic_ai_harness.experimental.acp._presentation import ToolCallPresenter
from pydantic_ai_harness.experimental.acp._session import ACPSession, ACPSessionConfig, SessionConfigFunc
from pydantic_ai_harness.experimental.acp._store import SessionStore
from pydantic_ai_harness.experimental.acp._v2_adapter import PydanticAIACPv2Agent
from pydantic_ai_harness.experimental.acp._v2_content import v2_mcp_servers_to_v1
from pydantic_ai_harness.experimental.acp._v2_session import ACPv2Session, V2SessionConfigFunc


class _V2UnsupportedV1Client(Client):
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


def _bridge_v1_session_config(
    session_config: SessionConfigFunc[AgentDepsT],
) -> V2SessionConfigFunc[AgentDepsT]:
    """Adapt a v1 `SessionConfigFunc` for ACP v2 sessions (exposing `cwd`, `session_id`, and converted MCP servers)."""
    client = _V2UnsupportedV1Client()

    def bridged(
        session: ACPv2Session,
    ) -> ACPSessionConfig[AgentDepsT] | Awaitable[ACPSessionConfig[AgentDepsT]]:
        v1_session = ACPSession(
            cwd=session.cwd,
            mcp_servers=v2_mcp_servers_to_v1(session.mcp_servers),
            client_capabilities=None,
            client=client,
            session_id=session.session_id,
        )
        return session_config(v1_session)

    return bridged


class ACPRouter(AgentProtocolRouter):
    """Dual-stack ACP v1/v2 `AgentProtocolRouter` that tracks and closes created v2 adapters.

    Calling `await router.run()` automatically calls `await router.aclose()` on exit. Embedders
    that wire connections manually instead of calling `run()` should call `await router.aclose()`
    during shutdown to cancel and await any remaining v2 background turns.
    """

    def __init__(
        self,
        *,
        v1: Callable[[V1AgentSideConnection], PydanticAIACPAgent[AgentDepsT, OutputDataT]],
        v2: Callable[[V2AgentSideConnection], PydanticAIACPv2Agent[AgentDepsT, OutputDataT]],
    ) -> None:
        self._v2_closers: list[Callable[[], Awaitable[None]]] = []

        def tracked_v2(conn: V2AgentSideConnection) -> PydanticAIACPv2Agent[AgentDepsT, OutputDataT]:
            adapter = v2(conn)
            self._v2_closers.append(adapter.aclose)
            return adapter

        super().__init__(v1=v1, v2=tracked_v2)

    async def aclose(self) -> None:
        """Cancel and await background turns across all created ACP v2 adapters."""
        with anyio.CancelScope(shield=True):
            for closer in list(self._v2_closers):
                await closer()
            self._v2_closers.clear()

    async def run(
        self,
        input_stream: asyncio.StreamWriter | None = None,
        output_stream: asyncio.StreamReader | None = None,
        *,
        stdio_buffer_limit_bytes: int = 50 * 1024 * 1024,
        **connection_kwargs: object,
    ) -> None:
        try:
            await super().run(
                input_stream=input_stream,
                output_stream=output_stream,
                stdio_buffer_limit_bytes=stdio_buffer_limit_bytes,
                **connection_kwargs,
            )
        finally:
            await self.aclose()


def create_acp_router(
    agent: AbstractAgent[AgentDepsT, OutputDataT],
    *,
    deps: AgentDepsT = None,
    name: str | None = None,
    version: str = DEFAULT_VERSION,
    session_config: SessionConfigFunc[AgentDepsT] | None = None,
    v2_session_config: V2SessionConfigFunc[AgentDepsT] | None = None,
    permission_policy: PermissionPolicy | None = None,
    prompt_capabilities: schema.PromptCapabilities | None = None,
    mcp_capabilities: schema.McpCapabilities | None = None,
    tool_presenter: ToolCallPresenter | None = None,
    session_store: SessionStore | None = None,
    models: Sequence[KnownModelName | str] | Literal['all'] | None = None,
    model_resolver: Callable[[str], Model | str] | None = None,
    usage_limits: UsageLimits | None = None,
    v1_agent_cls: type[PydanticAIACPAgent[AgentDepsT, OutputDataT]] | None = None,
    v2_agent_cls: type[PydanticAIACPv2Agent[AgentDepsT, OutputDataT]] | None = None,
) -> ACPRouter:
    """Build a dual-stack ACP v1/v2 [`ACPRouter`][pydantic_ai_harness.experimental.acp.ACPRouter] for `agent`.

    Negotiates ACP v2 when the client requests `protocolVersion >= 2`, and falls back to ACP v1
    for `protocolVersion == 1`. Calling `await router.run()` automatically tears down created v2
    background turn tasks on exit.

    Args:
        agent: The Pydantic AI agent to expose over ACP.
        deps: Dependencies passed to every agent run when `session_config` is not given.
        name: Name advertised to the client. Defaults to the agent's name, then `'pydantic-ai-agent'`.
        version: Version advertised to the client.
        session_config: Per-session factory deriving deps, capabilities, toolsets, and an optional
            workspace from the client's [`ACPSession`][pydantic_ai_harness.experimental.acp.ACPSession].
            Applies to both v1 and v2 connections (v2 sessions bridge `cwd`, `session_id`, and MCP
            servers into `ACPSession` with `client_capabilities=None` and no client fs/terminal RPCs).
        v2_session_config: Optional native [`ACPv2Session`][pydantic_ai_harness.experimental.acp.ACPv2Session]
            override for ACP v2 connections (which have no client fs/terminal RPCs). Requires
            `session_config` so v1 clients are never left silently unconfigured; pass
            [`PydanticAIACPv2Agent`][pydantic_ai_harness.experimental.acp.PydanticAIACPv2Agent]
            directly for a v2-only server.
        permission_policy: Scopes how "always allow"/"always reject" decisions are remembered.
        prompt_capabilities: Prompt content types the agent advertises support for.
        mcp_capabilities: MCP transports the agent advertises support for. Requires a
            `session_config` that connects them. On ACP v2, `session.mcp.stdio` is advertised
            automatically whenever `session_config` is set (matching v1's implicit stdio support).
        tool_presenter: Maps tool calls to rich ACP presentation (kind, file locations, diffs).
        session_store: Enables `session/load` (v1) and durable `session/resume` replay (v2) by
            persisting each committed turn.
        models: Models the client may switch between with the `model` session config option.
        model_resolver: Maps an advertised model id to the `Model` (or model string) used for the run.
        usage_limits: Per-run request/token ceilings applied to every agent run. By default, no
            request limit is applied.
        v1_agent_cls: Optional `PydanticAIACPAgent` subclass to instantiate for v1 connections
            (for example, to customize `initialize` auth methods).
        v2_agent_cls: Optional `PydanticAIACPv2Agent` subclass to instantiate for v2 connections
            (for example, to customize `initialize` auth methods) while keeping shared router teardown.
    """
    if v2_session_config is not None and session_config is None:
        raise ValueError(
            'v2_session_config overrides session_config for v2 connections and requires session_config '
            'so v1 clients are also configured (use PydanticAIACPv2Agent directly for a v2-only server)'
        )
    if mcp_capabilities is not None and session_config is None:
        raise ValueError('mcp_capabilities requires a session_config that connects the MCP servers')

    resolved_v2_config = (
        v2_session_config
        if v2_session_config is not None
        else (_bridge_v1_session_config(session_config) if session_config is not None else None)
    )
    resolved_v1_cls = v1_agent_cls if v1_agent_cls is not None else PydanticAIACPAgent[AgentDepsT, OutputDataT]
    resolved_v2_cls = v2_agent_cls if v2_agent_cls is not None else PydanticAIACPv2Agent[AgentDepsT, OutputDataT]

    def build_v1(_conn: V1AgentSideConnection) -> PydanticAIACPAgent[AgentDepsT, OutputDataT]:
        return resolved_v1_cls(
            agent,
            deps=deps,
            name=name,
            version=version,
            session_config=session_config,
            permission_policy=permission_policy,
            prompt_capabilities=prompt_capabilities,
            mcp_capabilities=mcp_capabilities,
            tool_presenter=tool_presenter,
            session_store=session_store,
            models=models,
            model_resolver=model_resolver,
            usage_limits=usage_limits,
        )

    def build_v2(_conn: V2AgentSideConnection) -> PydanticAIACPv2Agent[AgentDepsT, OutputDataT]:
        return resolved_v2_cls(
            agent,
            deps=deps,
            name=name,
            version=version,
            session_config=resolved_v2_config,
            permission_policy=permission_policy,
            prompt_capabilities=prompt_capabilities,
            mcp_capabilities=mcp_capabilities,
            tool_presenter=tool_presenter,
            session_store=session_store,
            models=models,
            model_resolver=model_resolver,
            usage_limits=usage_limits,
        )

    return ACPRouter(v1=build_v1, v2=build_v2)


async def run_acp_stdio(
    agent: AbstractAgent[AgentDepsT, OutputDataT],
    *,
    deps: AgentDepsT = None,
    name: str | None = None,
    version: str = DEFAULT_VERSION,
    session_config: SessionConfigFunc[AgentDepsT] | None = None,
    v2_session_config: V2SessionConfigFunc[AgentDepsT] | None = None,
    permission_policy: PermissionPolicy | None = None,
    prompt_capabilities: schema.PromptCapabilities | None = None,
    mcp_capabilities: schema.McpCapabilities | None = None,
    tool_presenter: ToolCallPresenter | None = None,
    session_store: SessionStore | None = None,
    models: Sequence[KnownModelName | str] | Literal['all'] | None = None,
    model_resolver: Callable[[str], Model | str] | None = None,
    usage_limits: UsageLimits | None = None,
) -> None:
    """Serve `agent` over stdin/stdout with dual-stack ACP v1/v2 negotiation until the client disconnects.

    This is the entry point an ACP client (such as Zed or a terminal UI) launches as a subprocess.
    It blocks for the lifetime of the connection and negotiates ACP v2 for v2 clients or ACP v1 for
    v1 clients via [`create_acp_router`][pydantic_ai_harness.experimental.acp.create_acp_router].
    Arguments are forwarded to
    [`PydanticAIACPAgent`][pydantic_ai_harness.experimental.acp.PydanticAIACPAgent] and
    [`PydanticAIACPv2Agent`][pydantic_ai_harness.experimental.acp.PydanticAIACPv2Agent]; see them
    for details.

    Args:
        agent: The Pydantic AI agent to expose over ACP.
        deps: Dependencies passed to every agent run when `session_config` is not given.
        name: Name advertised to the client. Defaults to the agent's name, then `'pydantic-ai-agent'`.
        version: Version advertised to the client.
        session_config: Per-session factory deriving deps, capabilities, toolsets, and an optional
            workspace from the client's [`ACPSession`][pydantic_ai_harness.experimental.acp.ACPSession].
            Applies to both v1 and v2 connections (v2 sessions bridge `cwd`, `session_id`, and MCP
            servers into `ACPSession` with `client_capabilities=None` and no client fs/terminal RPCs).
        v2_session_config: Optional native [`ACPv2Session`][pydantic_ai_harness.experimental.acp.ACPv2Session]
            override for ACP v2 connections (which have no client fs/terminal RPCs). Requires
            `session_config` so v1 clients are never left silently unconfigured (raises `ValueError`
            otherwise).
        permission_policy: Scopes how "always allow"/"always reject" decisions are remembered.
        prompt_capabilities: Prompt content types the agent advertises support for.
        mcp_capabilities: MCP transports the agent advertises support for. Requires a
            `session_config` that connects them. On ACP v2, `session.mcp.stdio` is advertised
            automatically whenever `session_config` is set.
        tool_presenter: Maps tool calls to rich ACP presentation (kind, file locations, diffs).
        session_store: Enables `session/load` (v1) and durable `session/resume` replay (v2) by
            persisting each committed turn.
        models: Models the client may switch between with the `model` session config option.
        model_resolver: Maps an advertised model id to the `Model` (or model string) used for the run.
        usage_limits: Per-run request/token ceilings applied to every agent run. By default, no
            request limit is applied.
    """
    router = create_acp_router(
        agent,
        deps=deps,
        name=name,
        version=version,
        session_config=session_config,
        v2_session_config=v2_session_config,
        permission_policy=permission_policy,
        prompt_capabilities=prompt_capabilities,
        mcp_capabilities=mcp_capabilities,
        tool_presenter=tool_presenter,
        session_store=session_store,
        models=models,
        model_resolver=model_resolver,
        usage_limits=usage_limits,
    )
    await router.run()


def run_acp_stdio_sync(
    agent: AbstractAgent[AgentDepsT, OutputDataT],
    *,
    deps: AgentDepsT = None,
    name: str | None = None,
    version: str = DEFAULT_VERSION,
    session_config: SessionConfigFunc[AgentDepsT] | None = None,
    v2_session_config: V2SessionConfigFunc[AgentDepsT] | None = None,
    permission_policy: PermissionPolicy | None = None,
    prompt_capabilities: schema.PromptCapabilities | None = None,
    mcp_capabilities: schema.McpCapabilities | None = None,
    tool_presenter: ToolCallPresenter | None = None,
    session_store: SessionStore | None = None,
    models: Sequence[KnownModelName | str] | Literal['all'] | None = None,
    model_resolver: Callable[[str], Model | str] | None = None,
    usage_limits: UsageLimits | None = None,
) -> None:
    """Synchronous wrapper around [`run_acp_stdio`][pydantic_ai_harness.experimental.acp.run_acp_stdio].

    Convenient as the `main()` of an ACP agent script, which clients launch as a subprocess.
    """
    asyncio.run(
        run_acp_stdio(
            agent,
            deps=deps,
            name=name,
            version=version,
            session_config=session_config,
            v2_session_config=v2_session_config,
            permission_policy=permission_policy,
            prompt_capabilities=prompt_capabilities,
            mcp_capabilities=mcp_capabilities,
            tool_presenter=tool_presenter,
            session_store=session_store,
            models=models,
            model_resolver=model_resolver,
            usage_limits=usage_limits,
        )
    )
