"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from inspect import isawaitable
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, Unpack

import acp
from acp import schema
from anyio import CancelScope, to_thread
from rich.console import Console

from pydantic_ai import RunContext
from pydantic_ai.agent import AbstractAgent
from pydantic_ai.agent.wrapper import WrapperAgent
from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CapabilityOrdering,
    DynamicCapability,
)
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
from pydantic_ai_pax.builtin_plugins.repo_context import active_global_file_paths
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Command, Commands
from pydantic_ai_pax.config import SETTING_FIELDS, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.hooks import PROJECT_HOOKS
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.model_settings import family_model_defaults, live_model_overrides
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ACPSurface, ACPUsageFunc, SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, ProcessPlugins, handling
from pydantic_ai_pax.runtime.permissions import KeepDelegatesChecked, without_interactive_handlers
from pydantic_ai_pax.runtime.session import (
    ModelDefaults,
    SavedContextWindows,
    SelectionFallback,
    SessionModels,
    StockAgent,
    global_files_authority,
    local_workspace,
    resolve_model_name,
)
from pydantic_ai_pax.runtime.stock_agent import open_configured_stock_agent
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, undecided_notice

TERMINAL_AUTH_ID = 'terminal'
"""The id of the one authentication method `pax acp` offers: `--login`, run by the client in a terminal."""

TERMINAL_AUTH_ARGS = ['--login']
"""What the client adds to the command it starts `pax acp` with.

ACP's auth-methods RFD and Zed append it, giving `pax acp --login`; the ACP Registry's docs say it replaces the
arguments, giving `pax --login`. Both sign in and exit, as the RFD asks.
"""


_EXCLUDED_PLUGINS: dict[str, str] = {
    'ask_user': 'requires a terminal',
    PROJECT_HOOKS: 'project `.pax/settings.json` does not apply',
}
"""Plugins `pax acp` excludes before loading and rejects via `-x`/`--plugin`, with their error reasons."""


_AdvertisedModels: TypeAlias = tuple[str, ...] | Literal['all'] | None


@dataclass(frozen=True, kw_only=True)
class _ComposedSurface:
    """Validated ACP surface composed from loaded plugins over `acp.*` settings and Pax defaults."""

    prompt_capabilities: schema.PromptCapabilities
    mcp_capabilities: schema.McpCapabilities | None
    tool_presenter: ToolCallPresenter
    models: _AdvertisedModels
    commands: Commands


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


def _keeps_launch_selection(model: Model | str | None) -> bool:
    return isinstance(model, Model) or (isinstance(model, str) and chain_name(model) is not None)


def _prepend_launch_model(default_model: Model | str | None, candidates: Sequence[str]) -> tuple[str, ...] | None:
    if _keeps_launch_selection(default_model):
        return None
    ordered = (default_model, *candidates) if isinstance(default_model, str) else candidates
    return tuple(dict.fromkeys(ordered)) or None


def _default_models(
    settings: Settings, saved_models: Sequence[str], default_model: Model | str | None
) -> _AdvertisedModels:
    if _keeps_launch_selection(default_model):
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

    def _flag(key: str, setting: bool, plugin_values: Sequence[bool | None]) -> bool:
        return setting if key in explicit_overrides else setting or any(bool(v) for v in plugin_values)

    return schema.PromptCapabilities(
        image=_flag('acp.prompt.image', settings.acp_prompt_image, [c.image for c in plugin_caps]),
        audio=_flag('acp.prompt.audio', settings.acp_prompt_audio, [c.audio for c in plugin_caps]),
        embedded_context=_flag(
            'acp.prompt.embedded_context',
            settings.acp_prompt_embedded_context,
            [c.embedded_context for c in plugin_caps],
        ),
    )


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
    list wins (keeping the launch model first as session default).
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
    registry = _surface_commands(surfaces)
    presenters = [s.tool_presenter for s in surfaces if s.tool_presenter is not None]
    tool_presenter = chain_presenters(*presenters, default_coding_presenter) if presenters else default_coding_presenter
    return _ComposedSurface(
        prompt_capabilities=prompt_caps,
        mcp_capabilities=mcp_caps,
        tool_presenter=tool_presenter,
        models=models,
        commands=registry,
    )


async def _context_window(store: SettingsStore, model: Model | str | None) -> int | None:
    if isinstance(model, str):
        saved = await to_thread.run_sync(saved_context_window, store, model)
        return saved or infer_model_profile(model).get('context_window')
    if isinstance(model, Model):
        return model.context_window
    return None


def _surface_commands(surfaces: Sequence[ACPSurface]) -> Commands:
    return _validate_commands([cmd for surface in surfaces if surface.commands is not None for cmd in surface.commands])


def _acp_commands(advertised: Commands, session_commands: Callable[[str], Commands]) -> tuple[ACPCommand, ...]:
    """Advertise `advertised` and dispatch each to the invoking session's own registry, usage errors as text."""

    async def _dispatch(session_id: str, text: str) -> str:
        try:
            return await session_commands(session_id).execute_async(text)
        except (ValueError, UserError) as exc:
            return str(exc)

    return tuple(
        ACPCommand(name=cmd.name, description=cmd.description, handler=_dispatch)
        for cmd in advertised
        if cmd.available()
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


class _SessionAgent(WrapperAgent[None, str]):
    """Dispatches each ACP prompt to that session's bound `StockAgent` via a `ContextVar`.

    Fails closed if accessed outside `prompt()`. Workaround while harness's `PydanticAIACPAgent` accepts a
    single agent and reads `self._agent` only inside `prompt()`; once `ACPSessionConfig` supports a
    per-session agent (https://github.com/pydantic/pydantic-ai/issues/15766), `_ManagedPaxACPAgent` can drop
    this wrapper.
    """

    def __init__(self, current: ContextVar[AbstractAgent[None, str] | None]) -> None:
        self._current = current

    @property
    def wrapped(self) -> AbstractAgent[None, str]:
        if (agent := self._current.get()) is None:
            raise RuntimeError('ACP session agent accessed outside an active prompt')
        return agent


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


class _AdapterOptions(TypedDict):
    """The `PydanticAIACPAgent` options `pax acp` sets on both of its adapters."""

    session_config: Callable[[ACPSession], Awaitable[ACPSessionConfig[None]]]
    usage_limits: UsageLimits
    prompt_capabilities: schema.PromptCapabilities
    mcp_capabilities: schema.McpCapabilities | None
    tool_presenter: ToolCallPresenter
    models: _AdvertisedModels
    commands: Sequence[ACPCommand]
    usage_update: Callable[[str, RunUsage], Awaitable[schema.UsageUpdate | None]]


class _ManagedPaxACPAgent(PaxACPAgent):
    """`PaxACPAgent` that dispatches each prompt to its session's bound agent and live-session context."""

    def __init__(
        self,
        *,
        session_context: Callable[[str], tuple[AbstractAgent[None, str], LiveRuntime]],
        on_close: Callable[[str], Awaitable[None]],
        name: str,
        version: str,
        **kwargs: Unpack[_AdapterOptions],
    ) -> None:
        self._current_agent: ContextVar[AbstractAgent[None, str] | None] = ContextVar('pax_acp_agent', default=None)
        super().__init__(
            _SessionAgent(self._current_agent),
            name=name,
            version=version,
            **kwargs,
        )
        self._session_context = session_context
        self._on_close = on_close

    async def prompt(
        self,
        session_id: str,
        prompt: list[
            schema.TextContentBlock
            | schema.ImageContentBlock
            | schema.AudioContentBlock
            | schema.ResourceContentBlock
            | schema.EmbeddedResourceContentBlock
        ],
        **kwargs: object,
    ) -> schema.PromptResponse:
        agent, live_session = self._session_context(session_id)
        token = self._current_agent.set(agent)
        with handling(live_session):
            try:
                return await super().prompt(session_id=session_id, prompt=prompt, **kwargs)
            finally:
                self._current_agent.reset(token)

    async def close_session(self, session_id: str, **kwargs: object) -> schema.CloseSessionResponse | None:
        response = await super().close_session(session_id, **kwargs)
        await self._on_close(session_id)
        return response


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


def _as_capability(capability: AgentCapability[None]) -> AbstractCapability[None]:
    return DynamicCapability[None](capability) if callable(capability) else capability


async def _session_config(
    session: ACPSession,
    *,
    store: SettingsStore,
    effective: Settings,
    configured: Sequence[AgentCapability[None]] = (),
    global_file_paths: Sequence[str] = (),
) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. Client MCP servers are connected only with `acp.connect_client_mcp_servers`;
    otherwise stderr names them. A workspace a loaded plugin supplies is kept instead of a local one.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    toolsets: list[AbstractToolset[None]] = []
    if session.mcp_servers:
        if effective.acp_connect_client_mcp_servers:
            toolsets = _connect_mcp_servers(session.mcp_servers, folder, approval=effective.acp_approval)
        else:
            names = ', '.join(server.name for server in session.mcp_servers)
            print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)
    path_authority = global_files_authority(global_file_paths, working_dir=folder)
    workspace: AgentCapability[None] | None = local_workspace(
        configured, folder, authority=trust.authority, path_authority=path_authority
    )
    capabilities: list[AbstractCapability[None]] = [_as_capability(workspace)] if workspace is not None else []
    return ACPSessionConfig(deps=None, capabilities=capabilities, toolsets=toolsets)


@dataclass
class _SavedModelOverrides(AbstractCapability[None]):
    """Saved `/model settings` overrides for the requested model, innermost so they win over plugin capabilities."""

    overrides: Callable[[str], ModelSettings]

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost', wrapped_by=[AbstractCapability])

    def get_model_settings(self) -> Callable[[RunContext[None]], ModelSettings]:
        return lambda ctx: self.overrides(ctx.model_id or ctx.model.model_name)


def _acp_model_overrides(store: SettingsStore, selected_model: str | None) -> Callable[[str], ModelSettings]:
    """Live `/model settings` overrides for ACP, using `selected_model` when it is a chain.

    Validates `selected_model` immediately (matching the shell) so invalid saved settings fail before a run.
    """
    is_chain = selected_model is not None and chain_name(selected_model) is not None
    resolvers: dict[str, Callable[[object], ModelSettings]] = {}
    if selected_model is not None:
        resolvers[selected_model] = live_model_overrides(store, selected_model)

    def resolve(name: str) -> ModelSettings:
        key = selected_model if is_chain and selected_model is not None else name
        if key not in resolvers:
            resolvers[key] = live_model_overrides(store, key)
        return resolvers[key](None)

    return resolve


async def _close_session_parts(loader: SessionPlugins[None], stack: AsyncExitStack, reason: SessionEndReason) -> None:
    """Close a session's agent stack and plugins independently so one error never skips the other."""
    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(loader.close, reason)
        cleanup.push_async_callback(stack.aclose)


def _plugin_loader(
    folder: Path,
    *,
    process: ProcessPlugins[None],
    store: SettingsStore,
    console: Console,
    effective: Settings,
    session_settings: Settings,
    template: StockAgent[None, str],
    model_name: str | None,
) -> tuple[SessionPlugins[None], ModelResolver, ModelDefaults[None]]:
    """A `SessionPlugins` rooted at `folder`, with `coder`'s `sub_agents` following `acp.sub_agents`."""
    models = ModelResolver(console=console, store=store, pool_accounts=lambda: effective.pool_accounts)
    model_defaults = ModelDefaults[None](family_model_defaults(store, model_name))
    loader = SessionPlugins[None](
        process=process,
        console=console,
        commands=Commands(workspace=lambda: folder),
        session_start=lambda: SessionStart(agent=template),
        setting=lambda key: session_settings.model_dump(mode='json', include={SETTING_FIELDS[key]})[
            SETTING_FIELDS[key]
        ],
        workspace=lambda: folder,
        resolve_model=models.resolve,
        model_settings=model_defaults.defaults,
        settings_overrides=None if effective.acp_sub_agents else {'coder': {'sub_agents': False}},
    )
    models.plugins = loader.model_providers
    return loader, models, model_defaults


@dataclass(frozen=True)
class _Session:
    agent: StockAgent[None, str]
    loader: SessionPlugins[None]
    stack: AsyncExitStack
    commands: Commands
    usage: ACPUsageFunc | None


async def _open_session_agent(
    session: ACPSession,
    *,
    open_loader: Callable[[Path], tuple[SessionPlugins[None], ModelResolver, ModelDefaults[None]]],
    store: SettingsStore,
    effective: Settings,
    template: StockAgent[None, str],
    model_name: str | None,
) -> tuple[_Session, ACPSessionConfig[None]]:
    """Load per-session plugins rooted at `session.cwd`, bind them onto a `StockAgent`, and return its ACP config."""
    loader, models, model_defaults = open_loader(Path(session.cwd).resolve())
    permissions = Permissions[None](effective.acp_approval)
    stack = AsyncExitStack()
    try:
        await loader.load_all(exclude=tuple(_EXCLUDED_PLUGINS))
        # Drop plugin ApprovalHandler and AskUser capabilities (such as `web`'s) so held writes/commands
        # reach the ACP client and `ask_user_question` cannot hang without a terminal or browser.
        plugin_capabilities = without_interactive_handlers(loader.run_capabilities())
        expanded = await models.expand(model_name) if model_name is not None else []
        selected_model = expanded[0] if expanded else model_name
        bound: list[AgentCapability[None]] = [
            *plugin_capabilities,
            permissions,
            KeepDelegatesChecked[None](permissions=permissions),
            NON_STRICT_SCHEMAS,
            SessionModels[None](lambda _, name: resolve_model_name(models.resolve, name)),
            *([] if len(expanded) <= 1 else [SelectionFallback[None](*expanded)]),
            *([] if not effective.instructions else [Capability[None](instructions=effective.instructions)]),
            SavedContextWindows[None](partial(saved_context_window, store)),
            model_defaults,
            _SavedModelOverrides(_acp_model_overrides(store, model_name)),
        ]
        session_agent = template.with_plugins(bound, model=selected_model)
        await stack.enter_async_context(session_agent)
        surfaces = tuple(loader.acp_surfaces().values())
        config = await _session_config(
            session,
            store=store,
            effective=effective,
            configured=plugin_capabilities,
            global_file_paths=active_global_file_paths(loader.loaded_plugins()),
        )
    except BaseException:
        with CancelScope(shield=True):
            await _close_session_parts(loader, stack, 'error')
        raise
    usage = next((s.usage for s in surfaces if s.usage is not None), None)
    return _Session(session_agent, loader, stack, _surface_commands(surfaces), usage), config


async def _context_usage(
    adapter: PydanticAIACPAgent[None, str],
    session_id: str,
    usage: RunUsage,
    *,
    store: SettingsStore,
    model: Model | str | None,
) -> schema.UsageUpdate | None:
    """The default `usage_update`: the last response's tokens against the session model's context window."""
    option = adapter.session_model_option(session_id)
    size = await _context_window(store, (option.current_value if option is not None else None) or model)
    if size is None or size <= 0:
        return None
    history = adapter.session_history(session_id) or ()
    last = next((msg for msg in reversed(history) if isinstance(msg, ModelResponse)), None)
    counted = last.usage if last is not None else usage
    return schema.UsageUpdate(
        session_update='usage_update', used=max(0, counted.input_tokens + counted.output_tokens), size=size
    )


def _adapter_options(
    composed: _ComposedSurface,
    *,
    store: SettingsStore,
    model: Model | str | None,
    usage_limits: UsageLimits,
    session_config: Callable[[ACPSession], Awaitable[ACPSessionConfig[None]]],
    adapter: Callable[[], PydanticAIACPAgent[None, str]],
    session: Callable[[str], _Session | None],
) -> _AdapterOptions:
    """The harness adapter options the composed surface sets; commands and `usage` run on the session's own plugins."""

    async def usage_update(session_id: str, usage: RunUsage) -> schema.UsageUpdate | None:
        if (entry := session(session_id)) is not None and entry.usage is not None:
            result = entry.usage(usage)
            return await result if isawaitable(result) else result
        return await _context_usage(adapter(), session_id, usage, store=store, model=model)

    return {
        'session_config': session_config,
        'usage_limits': usage_limits,
        'prompt_capabilities': composed.prompt_capabilities,
        'mcp_capabilities': composed.mcp_capabilities,
        'tool_presenter': composed.tool_presenter,
        'models': composed.models,
        'commands': _acp_commands(
            composed.commands, lambda session_id: entry.commands if (entry := session(session_id)) else Commands()
        ),
        'usage_update': usage_update,
    }


def _reject_excluded(launch_plugins: Sequence[str]) -> None:
    for plugin_name in launch_plugins:
        if (excluded_reason := _EXCLUDED_PLUGINS.get(plugin_name)) is not None:
            raise ValueError(f'`{plugin_name}` cannot run under `acp` ({excluded_reason})')


async def _launch_surfaces(loader: SessionPlugins[None]) -> tuple[ACPSurface, ...]:
    """Load plugins as a brief launch-folder session only to read their `ACPSurface`s, then unload them."""
    try:
        await loader.load_all(exclude=tuple(_EXCLUDED_PLUGINS))
        return tuple(loader.acp_surfaces().values())
    finally:
        with CancelScope(shield=True):
            await loader.close('exit')


@asynccontextmanager
async def _serving(adapter: PaxACPAgent) -> AsyncGenerator[PaxACPAgent]:
    """Yield `adapter`, draining its background tasks on exit."""
    try:
        yield adapter
    finally:
        await adapter.close()


@asynccontextmanager
async def _open_stock_acp_agent(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    effective: Settings,
    composed: _ComposedSurface,
) -> AsyncGenerator[PaxACPAgent]:
    """`pax acp --stock`: `open_configured_stock_agent` alone, under the `acp.*` policy settings."""
    permissions = Permissions[None](effective.acp_approval)
    async with open_configured_stock_agent(
        workspace=workspace,
        model=model,
        capabilities=[permissions, KeepDelegatesChecked[None](permissions=permissions)],
        plugin_settings={'coder': {'sub_agents': effective.acp_sub_agents}},
    ) as agent:
        adapter: PaxACPAgent = PaxACPAgent(
            agent,
            name=agent_name(),
            version=installed().version,
            **_adapter_options(
                composed,
                store=store,
                model=model,
                usage_limits=usage_limits,
                session_config=lambda session: _session_config(session, store=store, effective=effective),
                adapter=lambda: adapter,
                session=lambda _: None,
            ),
        )
        async with _serving(adapter):
            yield adapter


@asynccontextmanager
async def open_acp_agent(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    settings: Settings | None = None,
    stock: bool = False,
    launch_plugins: Sequence[str] = (),
) -> AsyncGenerator[PaxACPAgent]:
    """The ACP adapter over Pax, open until the context exits.

    `workspace` is where `pax acp` started; each session loads its own `SessionPlugins` rooted at the folder
    the client opens (`session.cwd`) and closes it on `session/close` or when this context exits. By default,
    loads the user's enabled, drop-in, and `-x` plugins (excluding `ask_user` and `project_hooks`, and without
    reading `.pax/settings.json`), applying their capabilities and model providers, with `acp.*` settings configuring
    approval, sub-agents, prompt capabilities, the model list, and client MCP servers. Pass `stock=True` to opt
    out and serve `open_configured_stock_agent` alone.

    ACP fixes its surface at `initialize`, before any session exists, so the plugins' `ACPSurface`s come from a
    brief launch session rooted at `workspace`, closed before serving; `commands` and `usage` then run on the
    invoking session's own plugins.
    """
    # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
    name, version = agent_name(), installed().version
    overrides = await to_thread.run_sync(store.overrides)
    saved_models = await to_thread.run_sync(store.models)
    effective = settings if settings is not None else resolve_settings(overrides, stored=True)
    compose = partial(
        _compose_surface,
        settings=effective,
        saved_models=saved_models,
        default_model=model,
        explicit_overrides=set(overrides),
    )
    if stock:
        if launch_plugins:
            raise ValueError('--stock cannot be combined with launch_plugins')
        async with _open_stock_acp_agent(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=usage_limits,
            effective=effective,
            composed=compose(()),
        ) as adapter:
            yield adapter
        return

    _reject_excluded(launch_plugins)
    console = Console(file=sys.stderr, force_terminal=False)
    process = ProcessPlugins[None](store=store, builtin=STOCK_PLUGINS, launch=launch_plugins)
    if launch_plugins:
        process.check_launch({}, console=console)

    model_name = model if isinstance(model, str) else None
    acp_updates: dict[str, object] = {'permissions': effective.acp_approval}
    if model_name is not None:
        acp_updates['model'] = model_name
    session_settings = effective.model_copy(update=acp_updates)
    template = StockAgent(
        model if isinstance(model, Model) else None,
        deps_type=type(None),
        output_type=str,
        capabilities=[],
    )
    open_loader = partial(
        _plugin_loader,
        process=process,
        store=store,
        console=console,
        effective=effective,
        session_settings=session_settings,
        template=template,
        model_name=model_name,
    )
    sessions: dict[str, _Session] = {}

    async def close_session(session_id: str) -> None:
        if (entry := sessions.pop(session_id, None)) is not None:
            with CancelScope(shield=True):
                await _close_session_parts(entry.loader, entry.stack, 'exit')

    async def build_session(session: ACPSession) -> ACPSessionConfig[None]:
        await close_session(session.session_id)
        entry, config = await _open_session_agent(
            session,
            open_loader=open_loader,
            store=store,
            effective=effective,
            template=template,
            model_name=model_name,
        )
        sessions[session.session_id] = entry
        return config

    def get_session_context(session_id: str) -> tuple[AbstractAgent[None, str], LiveRuntime]:
        entry = sessions.get(session_id)
        if entry is None:
            raise acp.RequestError.invalid_params({'session_id': f'Unknown session: {session_id}'})
        return entry.agent, entry.loader.live_session

    surface_loader, _models, _defaults = open_loader(workspace.resolve())
    composed = compose(await _launch_surfaces(surface_loader))
    reason: SessionEndReason = 'error'
    try:
        async with _serving(
            _ManagedPaxACPAgent(
                on_close=close_session,
                session_context=get_session_context,
                name=name,
                version=version,
                **_adapter_options(
                    composed,
                    store=store,
                    model=model,
                    usage_limits=usage_limits,
                    session_config=build_session,
                    adapter=lambda: adapter,
                    session=sessions.get,
                ),
            )
        ) as adapter:
            yield adapter
        reason = 'exit'
    finally:
        with CancelScope(shield=True):
            async with AsyncExitStack() as cleanup:
                for entry in list(sessions.values()):
                    cleanup.push_async_callback(_close_session_parts, entry.loader, entry.stack, reason)
                sessions.clear()


async def serve_acp(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    settings: Settings | None = None,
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
        stock=stock,
        launch_plugins=launch_plugins,
    ) as adapter:
        # `session/close` is still unstable in the ACP SDK, whose router rejects it without this, as harness's does.
        await acp.run_agent(adapter, use_unstable_protocol=True)
