"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import acp
from acp import schema
from anyio import CancelScope, to_thread
from rich.console import Console

from pydantic_ai.capabilities import AgentCapability
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness.experimental.acp import ACPSession, ACPSessionConfig, PydanticAIACPAgent
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import SETTING_FIELDS, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.session import (
    ModelDefaults,
    SavedContextWindows,
    SessionModels,
    StockAgent,
    local_workspace,
    resolve_model_name,
)
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, undecided_notice

TERMINAL_AUTH_ID = 'terminal'
"""The id of the one authentication method `pax acp` offers: `--login`, run by the client in a terminal."""

TERMINAL_AUTH_ARGS = ['--login']
"""What the client adds to the command it starts `pax acp` with.

ACP's auth-methods RFD and Zed append it, giving `pax acp --login`; the ACP Registry's docs say it replaces the
arguments, giving `pax --login`. Both sign in and exit, as the RFD asks.
"""


class PaxACPAgent(PydanticAIACPAgent[None, str]):
    """Harness's ACP adapter, offering Terminal Auth to a client that supports it.

    The client runs `pax acp --login` (or `pax --login`) in a terminal: the sign-in picker, which exits when done.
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
            description=(
                f'Runs {name} --login to sign in to openai-codex or github-copilot, then exits. For an API key '
                f'used as PROVIDER@PROFILE:MODEL, run {name} --login PROVIDER@PROFILE in a terminal.'
            ),
            args=TERMINAL_AUTH_ARGS,
        )
        return response.model_copy(update={'auth_methods': [method]})


def _runs_terminal_auth(capabilities: schema.ClientCapabilities | None) -> bool:
    """Whether the client can run a terminal authentication method, so the agent may offer one.

    ACP's `auth.terminal` says so; clients from before it, and the ACP Registry's validator, set
    `_meta['terminal-auth']` instead.
    """
    if capabilities is None:
        return False
    if isinstance(capabilities.auth, schema.AuthCapabilities) and capabilities.auth.terminal:
        return True
    return (capabilities.field_meta or {}).get('terminal-auth') is True


async def _session_config(session: ACPSession, *, store: SettingsStore) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. The MCP servers a client offers are not connected yet; stderr names them.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    if session.mcp_servers:
        names = ', '.join(server.name for server in session.mcp_servers)
        print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)
    # With nothing configured beside it, this is the folder's `LocalWorkspace`, which replaces the launch directory's.
    workspace: AgentCapability[None] | None = local_workspace([], folder, authority=trust.authority)
    # Cannot fail: with `configured` empty, `local_workspace` always returns a `LocalWorkspace` (a `WindowsWorkspace`
    # on Windows), never `None` or a capability function. The assert only narrows the declared return type.
    assert workspace is not None and not callable(workspace)
    return ACPSessionConfig(deps=None, capabilities=[workspace])


def _model_settings(store: SettingsStore, loader: SessionPlugins[None], name: str) -> ModelSettings | None:
    from pydantic_ai_pax.models.model_settings import model_settings_from_json

    return model_settings_from_json(store.model_settings(name), model=loader.settings_model(name)).to_model_settings()


@asynccontextmanager
async def _open_plugin_agent(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    settings: Settings | None,
    project: ProjectSettings | None,
    launch_plugins: Sequence[str],
) -> AsyncGenerator[StockAgent[None, str]]:
    """Open the ACP agent with the shell's plugin loader (`ask_user` excluded, `coder.sub_agents` from `acp.sub_agents`)."""
    root = workspace.resolve()
    resolved_project = (
        project if project is not None else await to_thread.run_sync(lambda: load_project_settings(root, store=store))
    )
    if resolved_project.pending_notice is not None:
        print(resolved_project.pending_notice, file=sys.stderr)
    effective = (
        settings
        if settings is not None
        else await to_thread.run_sync(
            lambda: resolve_settings(store.overrides() | resolved_project.overrides, stored=True)
        )
    )
    console = Console(file=sys.stderr, force_terminal=False)
    builtins = STOCK_PLUGINS if effective.acp_sub_agents else DEFAULT_PLUGINS
    process = ProcessPlugins[None](store=store, builtin=builtins, launch=launch_plugins)
    project_plugins = canonical_plugin_declarations(resolved_project.plugins)
    if launch_plugins:
        process.check_launch(project_plugins, console=console)
    if not effective.acp_sub_agents:
        declared = process.declared(project_plugins, console=console)
        if (coder := declared.get('coder')) is not None and coder.settings.get('sub_agents'):
            process.staged['coder'] = coder.model_copy(update={'settings': {**coder.settings, 'sub_agents': False}})

    model_name = model if isinstance(model, str) else None
    session_settings = effective.model_copy(update={'model': model_name}) if model_name is not None else effective
    template = StockAgent(
        model if isinstance(model, Model) else None, deps_type=type(None), output_type=str, capabilities=[]
    )
    models = ModelResolver(console=console, store=store, pool_accounts=lambda: effective.pool_accounts)
    loader: SessionPlugins[None]
    model_defaults = ModelDefaults[None](lambda name: _model_settings(store, loader, name))
    loader = SessionPlugins[None](
        process=process,
        console=console,
        commands=Commands(workspace=lambda: root),
        session_start=lambda: SessionStart(agent=template, settings=session_settings),
        project=resolved_project.plugins,
        setting=lambda key: effective.model_dump()[SETTING_FIELDS[key]],
        workspace=lambda: root,
        resolve_model=models.resolve,
        model_settings=model_defaults.defaults,
    )
    models.plugins = loader.model_providers
    reason: SessionEndReason = 'error'
    try:
        await loader.load_all(exclude=('ask_user',))
        bound: list[AgentCapability[None]] = [
            *loader.run_capabilities(),
            Permissions[None]('read-only'),
            NON_STRICT_SCHEMAS,
        ]
        if (local := local_workspace(bound, root)) is not None:
            bound.append(local)
        agent = template.with_plugins(
            [
                *bound,
                SessionModels[None](lambda _, name: resolve_model_name(models.resolve, name)),
                SavedContextWindows[None](partial(saved_context_window, store)),
                model_defaults,
            ],
            model=model_name,
        )
        async with agent:
            yield agent
        reason = 'exit'
    finally:
        with CancelScope(shield=True):
            await loader.close(reason)


@asynccontextmanager
async def open_acp_agent(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    settings: Settings | None = None,
    project: ProjectSettings | None = None,
    stock: bool = False,
    launch_plugins: Sequence[str] = (),
) -> AsyncGenerator[PaxACPAgent]:
    """The ACP adapter over Pax, open until the context exits.

    `workspace` is where `pax acp` started; each session replaces it with the folder the client opens.
    By default, loads the user's enabled, drop-in, and approved project plugins (excluding `ask_user`), with
    `coder`'s `sub_agents` governed by the `acp.sub_agents` setting (off by default while delegated approvals
    cannot reach an ACP client). Pass `stock=True` to opt out and serve `open_stock_agent` alone.

    Every file write and shell command is held for approval, which the adapter asks the client for.
    """
    agent_cm = (
        open_stock_agent(
            workspace=workspace,
            model=model,
            capabilities=[Permissions[None]('read-only')],
            plugin_settings={'coder': {'sub_agents': False}},
        )
        if stock
        else _open_plugin_agent(
            workspace=workspace,
            model=model,
            store=store,
            settings=settings,
            project=project,
            launch_plugins=launch_plugins,
        )
    )
    async with agent_cm as agent:
        yield PaxACPAgent(
            agent,
            # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
            name=agent_name(),
            version=installed().version,
            session_config=lambda session: _session_config(session, store=store),
            usage_limits=usage_limits,
        )


async def serve_acp(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    settings: Settings | None = None,
    project: ProjectSettings | None = None,
    stock: bool = False,
    launch_plugins: Sequence[str] = (),
) -> None:
    """Serve Pax over ACP on stdin and stdout until the client disconnects."""
    async with open_acp_agent(
        workspace=workspace,
        model=model,
        store=store,
        usage_limits=usage_limits,
        settings=settings,
        project=project,
        stock=stock,
        launch_plugins=launch_plugins,
    ) as adapter:
        # `session/close` is still unstable in the ACP SDK, whose router rejects it without this, as harness's does.
        await acp.run_agent(adapter, use_unstable_protocol=True)
