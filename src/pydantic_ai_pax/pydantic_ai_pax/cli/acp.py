"""`pax acp`: the stock agent served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from acp import schema
from acp.agent.connection import AgentSideConnection as V1AgentSideConnection
from acp.experimental.negotiation import AgentProtocolRouter
from acp.experimental.v2 import schema as v2_schema
from acp.experimental.v2.agent import AgentSideConnection as V2AgentSideConnection
from anyio import to_thread
from pydantic import JsonValue

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, DynamicCapability
from pydantic_ai.models import Model
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    ACPv2Session,
    PydanticAIACPAgent,
    PydanticAIACPv2Agent,
)
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.runtime.session import local_workspace, set_folder_authority, workspace_path_authority
from pydantic_ai_pax.runtime.stock_agent import open_configured_stock_agent
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, undecided_notice

TERMINAL_AUTH_ID = 'terminal'
"""The id of the one authentication method `pax acp` offers: `--login`, run by the client in a terminal."""

TERMINAL_AUTH_ARGS = ['--login']
"""What the client adds to the command it starts `pax acp` with.

ACP's auth-methods RFD and Zed append it, giving `pax acp --login`; the ACP Registry's docs say it replaces the
arguments, giving `pax --login`. Both sign in and exit, as the RFD asks.
"""


def _terminal_auth_description(name: str) -> str:
    return (
        f'Runs {name} --login to sign in to openai-codex or github-copilot, then exits. For an API key '
        f'used as PROVIDER@PROFILE:MODEL, run {name} --login PROVIDER@PROFILE in a terminal.'
    )


class PaxACPAgent(PydanticAIACPAgent[None, str]):
    """Harness's ACP v1 adapter, offering Terminal Auth to a client that supports it.

    The client runs `pax acp --login` (or `pax --login`) in a terminal: the sign-in picker, which exits when done.
    Only the sign-ins kept with your credentials reach `open_stock_agent`'s models: `openai-codex`,
    `github-copilot`, and `PROVIDER@PROFILE` for `PROVIDER@PROFILE:MODEL`. A `/keys` entry reaches a model only
    through `/model settings`, in the settings database `open_stock_agent` does not read, so it is not offered.
    `authenticate` stays harness's no-op: credentials are read when a turn runs.
    """

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: schema.ClientCapabilities | None = None,
        client_info: schema.Implementation | None = None,
        **kwargs: object,
    ) -> schema.InitializeResponse:
        response = await super().initialize(protocol_version, client_capabilities, client_info, **kwargs)
        if not _runs_terminal_auth(client_capabilities):
            return response
        name = command_name()
        method = schema.TerminalAuthMethod(
            type='terminal',
            id=TERMINAL_AUTH_ID,
            name=f'Sign in with {name}',
            description=_terminal_auth_description(name),
            args=TERMINAL_AUTH_ARGS,
        )
        return response.model_copy(update={'auth_methods': [method]})


class PaxACPv2Agent(PydanticAIACPv2Agent[None, str]):
    """Harness's ACP v2 adapter, offering Terminal Auth to a v2 client that supports it."""

    async def initialize(
        self,
        protocol_version: int,
        info: v2_schema.Implementation,
        capabilities: v2_schema.ClientCapabilities | None = None,
        **kwargs: object,
    ) -> v2_schema.InitializeResponse:
        response = await super().initialize(protocol_version, info, capabilities, **kwargs)
        if not _runs_terminal_auth_v2(capabilities):
            return response
        name = command_name()
        method = v2_schema.TerminalAuthMethod(
            method_id=TERMINAL_AUTH_ID,
            name=f'Sign in with {name}',
            description=_terminal_auth_description(name),
            args=TERMINAL_AUTH_ARGS,
        )
        return response.model_copy(update={'auth_methods': [method]})


def _runs_terminal_auth(capabilities: schema.ClientCapabilities | None) -> bool:
    """Whether the v1 client can run a terminal authentication method, so the agent may offer one.

    ACP's `auth.terminal` says so; clients from before it, and the ACP Registry's validator, set
    `_meta['terminal-auth']` instead.
    """
    if capabilities is None:
        return False
    if isinstance(capabilities.auth, schema.AuthCapabilities) and capabilities.auth.terminal:
        return True
    return (capabilities.field_meta or {}).get('terminal-auth') is True


def _runs_terminal_auth_v2(capabilities: v2_schema.ClientCapabilities | None) -> bool:
    """Whether the v2 client can run a terminal authentication method, so the agent may offer one."""
    if capabilities is None:
        return False
    if capabilities.auth is not None and capabilities.auth.terminal is not None:
        return True
    return (capabilities.field_meta or {}).get('terminal-auth') is True


async def _session_config(
    session: ACPSession | ACPv2Session, *, store: SettingsStore, global_file_paths: Sequence[str]
) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    As in the terminal app, vendored code, git submodules and `workspace.untrusted_paths` get no authority there.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. The MCP servers a client offers are not connected yet; stderr names them.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    resolved = str(await to_thread.run_sync(folder.resolve))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    if session.mcp_servers:
        names = ', '.join(
            server.type if isinstance(server, v2_schema.OtherMcpServer) else server.name
            for server in session.mcp_servers
        )
        print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)

    async def workspace(ctx: RunContext[None]) -> AbstractCapability[None]:
        # Built each turn, so a `workspace.untrusted_paths` you change applies from the next prompt.
        path_authority = await to_thread.run_sync(
            lambda: workspace_path_authority(
                global_file_paths, store.load().workspace_untrusted_paths, working_dir=folder, authority=trust.authority
            )
        )
        # For `folder_authority` and Review, as `Session` sets it in the terminal.
        set_folder_authority(resolved, trust.authority, path_authority)
        # With nothing configured beside it, this is the folder's `LocalWorkspace` (a `WindowsWorkspace` on Windows),
        # which replaces the launch directory's; the assert only narrows the declared return type.
        local: AgentCapability[None] | None = local_workspace(
            [], folder, authority=trust.authority, path_authority=path_authority
        )
        assert local is not None and not callable(local)
        return local

    return ACPSessionConfig(deps=None, capabilities=[DynamicCapability[None](workspace)])


_PROMPT_CAPABILITIES = schema.PromptCapabilities(embedded_context=True)


async def _advertised_models(model: Model | str | None, *, store: SettingsStore) -> tuple[str, ...] | None:
    """Selectable models for ACP's `model` config option: the configured model first, then saved non-chain models."""
    if isinstance(model, Model):
        return None
    saved = await to_thread.run_sync(store.models)
    candidates = (model, *saved) if model is not None else saved
    advertised = tuple(dict.fromkeys(name for name in candidates if chain_name(name) is None))
    return advertised or None


def _saved_global_file_paths(store: SettingsStore) -> tuple[str, ...]:
    """Saved user-global instruction paths for `pax acp`, honoring both `/set` and saved `repo_context` opt-outs."""
    for plugin in store.plugins():
        if plugin.id == 'repo_context' and (not plugin.enabled or plugin.settings.get('global_files') is False):
            return ()
    return tuple(store.load().repo_context_global_file_paths)


@asynccontextmanager
async def _open_acp_stock_context(
    *, workspace: Path, model: Model | str | None, store: SettingsStore
) -> AsyncGenerator[tuple[Agent[None, str], tuple[str, ...] | None, tuple[str, ...]]]:
    """Open the configured stock agent alongside advertised models and user-global instruction paths."""
    models = await _advertised_models(model, store=store)
    global_file_paths = await to_thread.run_sync(_saved_global_file_paths, store)
    acp_settings: dict[str, JsonValue] = {'repo_context.global_file_paths': [*global_file_paths]}
    async with open_configured_stock_agent(
        workspace=workspace,
        model=model,
        capabilities=[Permissions[None]('read-only')],
        plugin_settings={'coder': {'sub_agents': False}, 'repo_context': {'global_files': bool(global_file_paths)}},
        setting=acp_settings.__getitem__,
    ) as agent:
        yield agent, models, global_file_paths


@asynccontextmanager
async def open_acp_agent(
    *, workspace: Path, model: Model | str | None, store: SettingsStore, usage_limits: UsageLimits
) -> AsyncGenerator[PaxACPAgent]:
    """The ACP v1 adapter over the stock agent, open until the context exits.

    `workspace` is where `pax acp` started; each session replaces it with the folder the client opens.

    Every file write and shell command is held for approval, which the adapter asks the client for. `sub_agents`
    is off: a delegated task cannot pass an approval up to the client yet
    (https://github.com/pydantic/pydantic-ai/issues/4302).
    """
    async with _open_acp_stock_context(workspace=workspace, model=model, store=store) as (
        agent,
        models,
        global_file_paths,
    ):
        yield PaxACPAgent(
            agent,
            # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
            name=agent_name(),
            version=installed().version,
            session_config=lambda session: _session_config(session, store=store, global_file_paths=global_file_paths),
            prompt_capabilities=_PROMPT_CAPABILITIES,
            models=models,
            usage_limits=usage_limits,
        )


@asynccontextmanager
async def open_acp_router(
    *, workspace: Path, model: Model | str | None, store: SettingsStore, usage_limits: UsageLimits
) -> AsyncGenerator[AgentProtocolRouter]:
    """Dual-stack ACP v1/v2 router over the stock agent, open until the context exits."""
    v2_adapters: list[PaxACPv2Agent] = []
    async with _open_acp_stock_context(workspace=workspace, model=model, store=store) as (
        agent,
        models,
        global_file_paths,
    ):
        agent_id = agent_name()
        agent_version = installed().version

        def build_v1(_conn: V1AgentSideConnection) -> PaxACPAgent:
            return PaxACPAgent(
                agent,
                name=agent_id,
                version=agent_version,
                session_config=lambda session: _session_config(
                    session, store=store, global_file_paths=global_file_paths
                ),
                prompt_capabilities=_PROMPT_CAPABILITIES,
                models=models,
                usage_limits=usage_limits,
            )

        def build_v2(_conn: V2AgentSideConnection) -> PaxACPv2Agent:
            adapter = PaxACPv2Agent(
                agent,
                name=agent_id,
                version=agent_version,
                session_config=lambda session: _session_config(
                    session, store=store, global_file_paths=global_file_paths
                ),
                prompt_capabilities=_PROMPT_CAPABILITIES,
                models=models,
                usage_limits=usage_limits,
            )
            v2_adapters.append(adapter)
            return adapter

        try:
            yield AgentProtocolRouter(v1=build_v1, v2=build_v2)
        finally:
            with anyio.CancelScope(shield=True):
                for adapter in v2_adapters:
                    await adapter.aclose()


async def serve_acp(
    *, workspace: Path, model: Model | str | None, store: SettingsStore, usage_limits: UsageLimits
) -> None:
    """Serve the stock agent over dual-stack ACP v1/v2 on stdin and stdout until the client disconnects."""
    async with open_acp_router(workspace=workspace, model=model, store=store, usage_limits=usage_limits) as router:
        await router.run()
