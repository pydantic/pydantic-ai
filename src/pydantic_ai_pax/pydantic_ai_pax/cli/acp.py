"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Callable, Collection, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal, TypeAlias

import acp
from acp import schema
from anyio import CancelScope, to_thread
from rich.console import Console

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, infer_model_profile, known_model_names
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.experimental.acp import (
    ACPCommand,
    ACPSession,
    ACPSessionConfig,
    McpServer,
    PydanticAIACPAgent,
    ToolCallPresenter,
    chain_presenters,
    default_coding_presenter,
)
from pydantic_ai_harness.permissions import PermissionMode, Permissions
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import SETTING_FIELDS, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ACPSurface, SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.permissions import KeepDelegatesChecked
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


_AdvertisedModels: TypeAlias = tuple[str, ...] | Literal['all'] | None


@dataclass(frozen=True, kw_only=True)
class _ComposedSurface:
    """Validated ACP surface composed from loaded plugins over `acp.*` settings and Pax defaults."""

    prompt_capabilities: schema.PromptCapabilities
    mcp_capabilities: schema.McpCapabilities | None
    tool_presenter: ToolCallPresenter
    models: _AdvertisedModels
    commands: Commands
    usage: Callable[[RunUsage], schema.UsageUpdate] | None


def _validate_models(value: Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str | bytes):
        raise TypeError(f'ACPSurface.models must be a sequence of model names, got {type(value).__name__}')
    result: list[str] = []
    for item in value:
        if not item.strip():
            raise ValueError(f'ACPSurface.models entries must be non-empty strings, got {item!r}')
        result.append(item)
    return tuple(dict.fromkeys(result))


def _validate_commands(commands: Sequence[Command]) -> Commands:
    registry = Commands()
    registry.register_many(commands)
    return registry


def _prepend_launch_model(default_model: Model | str | None, candidates: Sequence[str]) -> tuple[str, ...] | None:
    if isinstance(default_model, Model):
        return None
    ordered = (default_model, *candidates) if isinstance(default_model, str) else candidates
    return tuple(dict.fromkeys(ordered)) or None


def _default_models(
    settings: Settings, saved_models: Sequence[str], default_model: Model | str | None
) -> _AdvertisedModels:
    if isinstance(default_model, Model):
        return None
    if settings.acp_models == 'all':
        return _prepend_launch_model(default_model, known_model_names()) if isinstance(default_model, str) else 'all'
    if settings.acp_models == 'saved':
        return _prepend_launch_model(default_model, [name for name in saved_models if chain_name(name) is None])
    return None


def _merge_prompt_capabilities(
    settings: Settings, surfaces: Sequence[ACPSurface], explicit_overrides: Collection[str]
) -> schema.PromptCapabilities:
    """Resolve `prompt_capabilities`: explicit user `acp.prompt.*` overrides win; unset keys OR-merge with plugins."""
    plugin_caps = [s.prompt_capabilities for s in surfaces if s.prompt_capabilities is not None]
    image = (
        settings.acp_prompt_image
        if 'acp.prompt.image' in explicit_overrides
        else settings.acp_prompt_image or any(bool(c.image) for c in plugin_caps)
    )
    audio = (
        settings.acp_prompt_audio
        if 'acp.prompt.audio' in explicit_overrides
        else settings.acp_prompt_audio or any(bool(c.audio) for c in plugin_caps)
    )
    embedded_context = (
        settings.acp_prompt_embedded_context
        if 'acp.prompt.embedded_context' in explicit_overrides
        else settings.acp_prompt_embedded_context or any(bool(c.embedded_context) for c in plugin_caps)
    )
    return schema.PromptCapabilities(image=image, audio=audio, embedded_context=embedded_context)


def _resolve_models(
    surfaces: Sequence[ACPSurface],
    *,
    settings: Settings,
    saved_models: Sequence[str],
    default_model: Model | str | None,
    explicit_overrides: Collection[str],
) -> _AdvertisedModels:
    if 'acp.models' in explicit_overrides:
        return _default_models(settings, saved_models, default_model)
    raw_models = next((s.models for s in surfaces if s.models is not None), None)
    if raw_models is None:
        return _default_models(settings, saved_models, default_model)
    return _prepend_launch_model(default_model, _validate_models(raw_models))


def _compose_surface(
    surfaces: Sequence[ACPSurface],
    *,
    settings: Settings,
    saved_models: Sequence[str],
    default_model: Model | str | None,
    explicit_overrides: Collection[str],
) -> _ComposedSurface:
    """Compose plugin `ACPSurface`s with `acp.*` settings and validate against the ACP schema before `initialize`.

    Presenters chain in load order ahead of `default_coding_presenter`. Explicit `acp.prompt.*` user overrides
    win; otherwise `prompt_capabilities` are OR-merged field-by-field across defaults and every plugin surface.
    `commands` from every plugin surface are concatenated in load order (duplicate names fail loudly at launch).
    An explicit `acp.models` user override wins over `ACPSurface.models`; otherwise the first non-`None` plugin
    list wins (keeping the launch model first as session default). First non-`None` wins for `usage`.
    """
    prompt_caps = _merge_prompt_capabilities(settings, surfaces, explicit_overrides)
    mcp_caps = schema.McpCapabilities(http=True, sse=True) if settings.acp_connect_client_mcp_servers else None
    models = _resolve_models(
        surfaces,
        settings=settings,
        saved_models=saved_models,
        default_model=default_model,
        explicit_overrides=explicit_overrides,
    )
    registry = _validate_commands(
        [cmd for surface in surfaces if surface.commands is not None for cmd in surface.commands]
    )
    presenters = [s.tool_presenter for s in surfaces if s.tool_presenter is not None]
    tool_presenter = chain_presenters(*presenters, default_coding_presenter) if presenters else default_coding_presenter
    usage = next((s.usage for s in surfaces if s.usage is not None), None)
    return _ComposedSurface(
        prompt_capabilities=prompt_caps,
        mcp_capabilities=mcp_caps,
        tool_presenter=tool_presenter,
        models=models,
        commands=registry,
        usage=usage,
    )


async def _context_window(store: SettingsStore, model: Model | str | None) -> int | None:
    if isinstance(model, str):
        saved = await to_thread.run_sync(saved_context_window, store, model)
        return saved or infer_model_profile(model).get('context_window')
    if isinstance(model, Model):
        return model.context_window
    return None


def _acp_commands(registry: Commands) -> tuple[ACPCommand, ...]:
    """Map Pax `Command`s onto harness `ACPCommand`s, surfacing usage errors as message text."""

    async def _dispatch(text: str) -> str:
        try:
            return await registry.execute_async(text)
        except (ValueError, UserError) as exc:
            return str(exc)

    return tuple(
        ACPCommand(name=cmd.name, description=cmd.description, handler=_dispatch) for cmd in registry if cmd.available()
    )


def _connect_mcp_servers(
    servers: Sequence[McpServer], folder: Path, *, approval: PermissionMode
) -> list[AbstractToolset[None]]:
    from pydantic_ai.mcp import MCPToolset
    from pydantic_ai_pax.mcp.client import SSETransport, StdioTransport, StreamableHttpTransport, http_client

    toolsets: list[AbstractToolset[None]] = []
    unsupported: list[str] = []
    for server in servers:
        if isinstance(server, schema.McpServerStdio):
            transport: StdioTransport | StreamableHttpTransport | SSETransport = StdioTransport(
                command=server.command,
                args=list(server.args),
                env={var.name: var.value for var in server.env} or None,
                cwd=str(folder),
                keep_alive=False,
            )
            toolset: AbstractToolset[None] = MCPToolset(transport, id=server.name)
        elif isinstance(server, schema.HttpMcpServer):
            transport = StreamableHttpTransport(
                url=server.url,
                headers={header.name: header.value for header in server.headers} or None,
                httpx_client_factory=http_client,
            )
            toolset = MCPToolset(transport, id=server.name)
        elif isinstance(server, schema.SseMcpServer):
            transport = SSETransport(
                url=server.url,
                headers={header.name: header.value for header in server.headers} or None,
                httpx_client_factory=http_client,
            )
            toolset = MCPToolset(transport, id=server.name)
        else:
            unsupported.append(server.name)
            continue
        # External client-supplied MCP servers bypass Pax's local permission rules unless gated here.
        toolsets.append(toolset if approval == 'full' else toolset.approval_required())
    if unsupported:
        print(f'Unsupported client MCP server transport: {", ".join(unsupported)}.', file=sys.stderr)
    return toolsets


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


async def _session_config(
    session: ACPSession,
    *,
    store: SettingsStore,
    connect_mcp_servers: bool,
    approval: PermissionMode,
    configured_capabilities: Sequence[AgentCapability[None]],
) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. Client MCP servers are connected only when `acp.connect_client_mcp_servers`
    is enabled; otherwise stderr names them. Plugin-provided workspaces are preserved rather than overridden.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    toolsets: list[AbstractToolset[None]] = []
    if session.mcp_servers:
        if connect_mcp_servers:
            toolsets = _connect_mcp_servers(session.mcp_servers, folder, approval=approval)
        else:
            names = ', '.join(server.name for server in session.mcp_servers)
            print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)
    workspace: AgentCapability[None] | None = local_workspace(
        configured_capabilities, folder, authority=trust.authority
    )
    capabilities: list[AbstractCapability[None]] = [workspace] if isinstance(workspace, AbstractCapability) else []
    return ACPSessionConfig(deps=None, capabilities=capabilities, toolsets=toolsets)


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
) -> AsyncGenerator[
    tuple[
        StockAgent[None, str],
        tuple[ACPSurface, ...],
        tuple[AgentCapability[None], ...],
        Settings,
    ]
]:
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
    setting_overrides = None if effective.acp_sub_agents else {'coder': {'sub_agents': False}}
    process = ProcessPlugins[None](
        store=store,
        builtin=builtins,
        launch=launch_plugins,
        setting_overrides=setting_overrides,
    )
    project_plugins = canonical_plugin_declarations(resolved_project.plugins)
    if launch_plugins:
        process.check_launch(project_plugins, console=console)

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
        plugin_capabilities = tuple(loader.run_capabilities())
        permissions = Permissions[None](effective.acp_approval)
        bound: list[AgentCapability[None]] = [
            *plugin_capabilities,
            permissions,
            KeepDelegatesChecked[None](permissions=permissions),
            NON_STRICT_SCHEMAS,
        ]
        agent = template.with_plugins(
            [
                *bound,
                SessionModels[None](lambda _, name: resolve_model_name(models.resolve, name)),
                SavedContextWindows[None](partial(saved_context_window, store)),
                model_defaults,
            ],
            model=model_name,
        )
        plugin_surfaces = tuple(loader.acp_surfaces().values())
        async with agent:
            yield agent, plugin_surfaces, plugin_capabilities, effective
        reason = 'exit'
    finally:
        with CancelScope(shield=True):
            await loader.close(reason)


def _build_pax_adapter(
    agent: AbstractAgent[None, str],
    *,
    composed: _ComposedSurface,
    effective: Settings,
    store: SettingsStore,
    model: Model | str | None,
    usage_limits: UsageLimits,
    configured_capabilities: Sequence[AgentCapability[None]] = (),
) -> PaxACPAgent:
    adapter: PaxACPAgent

    async def _usage_update(session_id: str, usage: RunUsage) -> schema.UsageUpdate | None:
        if composed.usage is not None:
            return composed.usage(usage)
        option = adapter.session_model_option(session_id)
        size = await _context_window(store, (option.current_value if option is not None else None) or model)
        if size is None or size <= 0:
            return None
        history = adapter.session_history(session_id) or ()
        last_response = next((msg for msg in reversed(history) if isinstance(msg, ModelResponse)), None)
        used = (
            last_response.usage.input_tokens + last_response.usage.output_tokens
            if last_response is not None
            else usage.input_tokens + usage.output_tokens
        )
        return schema.UsageUpdate(session_update='usage_update', used=max(0, used), size=size)

    adapter = PaxACPAgent(
        agent,
        # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
        name=agent_name(),
        version=installed().version,
        session_config=lambda session: _session_config(
            session,
            store=store,
            connect_mcp_servers=effective.acp_connect_client_mcp_servers,
            approval=effective.acp_approval,
            configured_capabilities=configured_capabilities,
        ),
        prompt_capabilities=composed.prompt_capabilities,
        mcp_capabilities=composed.mcp_capabilities,
        tool_presenter=composed.tool_presenter,
        models=composed.models,
        usage_limits=usage_limits,
        commands=_acp_commands(composed.commands),
        usage_update=_usage_update,
    )
    return adapter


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
    `acp.*` settings configuring approval policy, sub-agents, prompt capabilities, model list, and client
    MCP server connection. Loaded plugins' `ACPSurface`s compose over those defaults and are validated
    against the ACP schema before `initialize`. Pass `stock=True` to opt out and serve `open_stock_agent`.
    """
    explicit_overrides = set(await to_thread.run_sync(store.overrides))
    saved_models = await to_thread.run_sync(store.models)
    if stock:
        effective = settings if settings is not None else await to_thread.run_sync(store.load)
        composed = _compose_surface(
            (),
            settings=effective,
            saved_models=saved_models,
            default_model=model,
            explicit_overrides=explicit_overrides,
        )
        permissions = Permissions[None](effective.acp_approval)
        async with open_stock_agent(
            workspace=workspace,
            model=model,
            capabilities=[permissions, KeepDelegatesChecked[None](permissions=permissions)],
            plugin_settings={'coder': {'sub_agents': effective.acp_sub_agents}},
        ) as agent:
            adapter = _build_pax_adapter(
                agent,
                composed=composed,
                effective=effective,
                store=store,
                model=model,
                usage_limits=usage_limits,
            )
            try:
                yield adapter
            finally:
                await adapter.close()
        return

    async with _open_plugin_agent(
        workspace=workspace,
        model=model,
        store=store,
        settings=settings,
        project=project,
        launch_plugins=launch_plugins,
    ) as (agent, plugin_surfaces, plugin_capabilities, effective):
        composed = _compose_surface(
            plugin_surfaces,
            settings=effective,
            saved_models=saved_models,
            default_model=model,
            explicit_overrides=explicit_overrides,
        )
        adapter = _build_pax_adapter(
            agent,
            composed=composed,
            effective=effective,
            store=store,
            model=model,
            usage_limits=usage_limits,
            configured_capabilities=plugin_capabilities,
        )
        try:
            yield adapter
        finally:
            await adapter.close()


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
