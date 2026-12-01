"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import asyncio
import contextlib
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from inspect import isawaitable
from pathlib import Path
from typing import Literal

import acp
from acp import schema
from anyio import CancelScope, to_thread
from rich.console import Console

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, CombinedCapability, WrapperCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models import Model, infer_model_profile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import AgentDepsT, RunContext
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_ai_harness.experimental.acp import (
    ACPSession,
    ACPSessionConfig,
    McpServer,
    PydanticAIACPAgent,
    ToolCallPresenter,
    chain_presenters,
    default_coding_presenter,
)
from pydantic_ai_harness.experimental.acp._content import PromptContentBlock
from pydantic_ai_harness.experimental.acp._session import McpServers, SessionConfigFunc
from pydantic_ai_harness.permissions import Permissions
from pydantic_ai_pax.app import open_stock_agent
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Command, Commands, is_command_input
from pydantic_ai_pax.config import SETTING_FIELDS, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import DEFAULT_PLUGINS, STOCK_PLUGINS
from pydantic_ai_pax.config.project_settings import ProjectSettings, load_project_settings
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import ACPSurface, SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import ProcessPlugins
from pydantic_ai_pax.runtime.permissions import ApprovalHandler, KeepDelegatesChecked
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


@dataclass(frozen=True, kw_only=True)
class _ComposedSurface:
    """Validated ACP surface composed from loaded plugins over `acp.*` settings and Pax defaults."""

    prompt_capabilities: schema.PromptCapabilities
    mcp_capabilities: schema.McpCapabilities | None
    tool_presenter: ToolCallPresenter
    models: tuple[str, ...] | Literal['all'] | None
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
    available = [schema.AvailableCommand(name=cmd.name, description=cmd.description) for cmd in commands]
    schema.AvailableCommandsUpdate(session_update='available_commands_update', available_commands=available)
    return registry


def _default_models(
    settings: Settings, store: SettingsStore, default_model: Model | str | None
) -> tuple[str, ...] | Literal['all'] | None:
    if settings.acp_models == 'all':
        return 'all'
    if settings.acp_models == 'saved':
        saved = store.models()
        ordered = [default_model, *saved] if isinstance(default_model, str) else saved
        return tuple(dict.fromkeys(ordered)) or None
    return None


def _merge_prompt_capabilities(settings: Settings, surfaces: Sequence[ACPSurface]) -> schema.PromptCapabilities:
    """OR-merge `acp.prompt.*` settings and every plugin's `prompt_capabilities` field by field."""
    plugin_caps = [s.prompt_capabilities for s in surfaces if s.prompt_capabilities is not None]
    return schema.PromptCapabilities(
        image=settings.acp_prompt_image or any(bool(c.image) for c in plugin_caps),
        audio=settings.acp_prompt_audio or any(bool(c.audio) for c in plugin_caps),
        embedded_context=settings.acp_prompt_embedded_context or any(bool(c.embedded_context) for c in plugin_caps),
    )


def _resolve_models(
    surfaces: Sequence[ACPSurface],
    *,
    settings: Settings,
    store: SettingsStore,
    default_model: Model | str | None,
    explicit_models_setting: bool,
) -> tuple[str, ...] | Literal['all'] | None:
    if explicit_models_setting:
        return _default_models(settings, store, default_model)
    raw_models = next((s.models for s in surfaces if s.models is not None), None)
    return _validate_models(raw_models) if raw_models is not None else _default_models(settings, store, default_model)


def _compose_surface(
    surfaces: Sequence[ACPSurface],
    *,
    settings: Settings,
    store: SettingsStore,
    default_model: Model | str | None,
    explicit_models_setting: bool,
) -> _ComposedSurface:
    """Compose plugin `ACPSurface`s with `acp.*` settings and validate against the ACP schema before `initialize`.

    Presenters chain in load order ahead of `default_coding_presenter`. `prompt_capabilities` are OR-merged
    with `acp.prompt.*` settings so a plugin can enable a capability without disabling what the user set.
    An explicit `acp.models` user override wins over `ACPSurface.models`; otherwise the first non-`None`
    plugin value wins for `models`, `commands`, and `usage`.
    """
    prompt_caps = _merge_prompt_capabilities(settings, surfaces)
    mcp_caps = schema.McpCapabilities(http=True, sse=True) if settings.acp_connect_client_mcp_servers else None
    models = _resolve_models(
        surfaces,
        settings=settings,
        store=store,
        default_model=default_model,
        explicit_models_setting=explicit_models_setting,
    )
    raw_commands = next((s.commands for s in surfaces if s.commands is not None), None)
    registry = _validate_commands(() if raw_commands is None else raw_commands)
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


def _context_window(store: SettingsStore, model: Model | str | None) -> int | None:
    if isinstance(model, str):
        saved = saved_context_window(store, model)
        return saved or infer_model_profile(model).get('context_window')
    if isinstance(model, Model):
        return model.context_window
    return None


def _connect_mcp_servers(servers: Sequence[McpServer], folder: Path) -> list[AbstractToolset[None]]:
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
            toolsets.append(MCPToolset(transport, id=server.name))
        elif isinstance(server, schema.HttpMcpServer):
            transport = StreamableHttpTransport(
                url=server.url,
                headers={header.name: header.value for header in server.headers} or None,
                httpx_client_factory=http_client,
            )
            toolsets.append(MCPToolset(transport, id=server.name))
        elif isinstance(server, schema.SseMcpServer):
            transport = SSETransport(
                url=server.url,
                headers={header.name: header.value for header in server.headers} or None,
                httpx_client_factory=http_client,
            )
            toolsets.append(MCPToolset(transport, id=server.name))
        else:
            unsupported.append(server.name)
    if unsupported:
        print(f'Unsupported client MCP server transport: {", ".join(unsupported)}.', file=sys.stderr)
    return toolsets


class PaxACPAgent(PydanticAIACPAgent[None, str]):
    """Harness's ACP adapter with Terminal Auth, slash commands, and usage updates.

    The client runs `pax acp --login` (or `pax --login`) in a terminal: the sign-in picker, which exits when done.
    `authenticate` stays harness's no-op: credentials are read when a turn runs.
    """

    def __init__(
        self,
        agent: AbstractAgent[None, str],
        *,
        name: str | None = None,
        version: str = '0.1.0',
        session_config: SessionConfigFunc[None] | None = None,
        prompt_capabilities: schema.PromptCapabilities | None = None,
        mcp_capabilities: schema.McpCapabilities | None = None,
        tool_presenter: ToolCallPresenter | None = None,
        models: Sequence[str] | Literal['all'] | None = None,
        usage_limits: UsageLimits | None = None,
        commands: Commands | None = None,
        usage_builder: Callable[[RunUsage], schema.UsageUpdate] | None = None,
        context_window: Callable[[str | None], int | None] | None = None,
    ) -> None:
        super().__init__(
            agent,
            name=name,
            version=version,
            session_config=session_config,
            prompt_capabilities=prompt_capabilities,
            mcp_capabilities=mcp_capabilities,
            tool_presenter=tool_presenter,
            models=models,
            usage_limits=usage_limits,
        )
        self._commands = commands or Commands()
        self._usage_builder = usage_builder
        self._context_window = context_window
        self._session_tasks: dict[str, set[asyncio.Task[None]]] = {}

    def _available_commands(self) -> list[schema.AvailableCommand]:
        return [
            schema.AvailableCommand(name=cmd.name, description=cmd.description)
            for cmd in self._commands
            if cmd.available()
        ]

    def _schedule_available_commands(self, session_id: str) -> None:
        available = self._available_commands()
        if not available or self._conn is None:
            return
        conn = self._conn
        update = schema.AvailableCommandsUpdate(
            session_update='available_commands_update',
            available_commands=available,
        )

        async def _send() -> None:
            if session_id not in self._sessions:
                return
            try:
                await conn.session_update(session_id=session_id, update=update)
            except (acp.RequestError, ConnectionError, BrokenPipeError, asyncio.CancelledError):
                pass
            except Exception as exc:  # noqa: BLE001
                print(f'Failed to send availableCommandsUpdate: {exc}', file=sys.stderr)

        loop = asyncio.get_running_loop()

        def _start() -> None:
            if session_id not in self._sessions:
                return
            task = loop.create_task(_send())
            bucket = self._session_tasks.setdefault(session_id, set())
            bucket.add(task)
            task.add_done_callback(bucket.discard)

        loop.call_soon(_start)

    async def _cancel_session_tasks(self, session_id: str) -> None:
        tasks = list(self._session_tasks.pop(session_id, ()))
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def close_background_tasks(self) -> None:
        """Cancel and await any pending notification tasks before the adapter closes."""
        for session_id in list(self._session_tasks):
            await self._cancel_session_tasks(session_id)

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

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | None = None,
        mcp_servers: McpServers = None,
        **kwargs: object,
    ) -> schema.NewSessionResponse:
        response = await super().new_session(
            cwd=cwd,
            additional_directories=additional_directories,
            mcp_servers=mcp_servers,
            **kwargs,
        )
        self._schedule_available_commands(response.session_id)
        return response

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: McpServers = None,
        additional_directories: list[str] | None = None,
        **kwargs: object,
    ) -> schema.LoadSessionResponse | None:
        response = await super().load_session(
            cwd=cwd,
            session_id=session_id,
            mcp_servers=mcp_servers,
            additional_directories=additional_directories,
            **kwargs,
        )
        self._schedule_available_commands(session_id)
        return response

    async def close_session(self, session_id: str, **kwargs: object) -> schema.CloseSessionResponse | None:
        await self._cancel_session_tasks(session_id)
        return await super().close_session(session_id=session_id, **kwargs)

    async def _run_command_turn(self, session_id: str, text: str) -> schema.PromptResponse:
        try:
            output = await self._commands.execute_async(text)
        except (ValueError, UserError) as exc:
            output = str(exc)
        if output and self._conn is not None and session_id in self._sessions:
            await self._conn.session_update(session_id=session_id, update=acp.update_agent_message_text(output))
        return schema.PromptResponse(stop_reason='end_turn')

    async def _dispatch_command(
        self, session_id: str, prompt: list[PromptContentBlock]
    ) -> schema.PromptResponse | None:
        if len(prompt) != 1 or not isinstance(prompt[0], schema.TextContentBlock):
            return None
        text = prompt[0].text.strip()
        if not is_command_input(text):
            return None
        name = text.split(maxsplit=1)[0][1:]
        if self._commands.get(name) is None:
            return None
        state = self._sessions.get(session_id)
        if state is None:
            raise acp.RequestError.invalid_params({'session_id': session_id})
        async with state.lock:
            if self._sessions.get(session_id) is not state:
                raise acp.RequestError.invalid_params(
                    {'session_id': session_id, 'reason': 'session was closed while the command was queued'}
                )
            state.cancel_requested = False
            turn = asyncio.ensure_future(self._run_command_turn(session_id, text))
            state.active_turn = turn
            try:
                return await asyncio.shield(turn)
            except asyncio.CancelledError:
                if turn.done() and state.cancel_requested:
                    return schema.PromptResponse(stop_reason='cancelled')
                if state.cancel_requested:
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.shield(turn)
                    raise
                turn.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await turn
                raise
            finally:
                state.active_turn = None
                state.cancel_requested = False

    def _build_usage_update(self, session_id: str, usage: schema.Usage) -> schema.UsageUpdate | None:
        if self._usage_builder is not None:
            run_usage = self.session_last_usage(session_id)
            return None if run_usage is None else self._usage_builder(run_usage)
        if self._context_window is None:
            return None
        option = self.session_model_option(session_id)
        size = self._context_window(option.current_value if option is not None else None)
        if size is None or size <= 0:
            return None
        history = self.session_history(session_id) or ()
        last_response = next((msg for msg in reversed(history) if isinstance(msg, ModelResponse)), None)
        used = (
            last_response.usage.input_tokens + last_response.usage.output_tokens
            if last_response is not None
            else usage.input_tokens + usage.output_tokens
        )
        return schema.UsageUpdate(session_update='usage_update', used=max(0, used), size=size)

    async def prompt(
        self,
        session_id: str,
        prompt: list[PromptContentBlock],
        **kwargs: object,
    ) -> schema.PromptResponse:
        if (command_response := await self._dispatch_command(session_id, prompt)) is not None:
            return command_response
        response = await super().prompt(session_id=session_id, prompt=prompt, **kwargs)
        if response.usage is not None and self._conn is not None:
            if (usage_update := self._build_usage_update(session_id, response.usage)) is not None:
                await self._conn.session_update(session_id=session_id, update=usage_update)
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


def _strip_approval_handler(capability: AbstractCapability[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
    if isinstance(capability, ApprovalHandler):
        return None
    if isinstance(capability, WrapperCapability):
        return None if _strip_approval_handler(capability.wrapped) is None else capability
    if isinstance(capability, CombinedCapability):
        kept = [c for child in capability.capabilities if (c := _strip_approval_handler(child)) is not None]
        if len(kept) == len(capability.capabilities):
            return capability
        return CombinedCapability(kept) if kept else None
    return capability


def _wrap_capability_factory(
    factory: Callable[
        [RunContext[AgentDepsT]],
        AbstractCapability[AgentDepsT] | Awaitable[AbstractCapability[AgentDepsT] | None] | None,
    ],
) -> AgentCapability[AgentDepsT]:
    async def _filtered(ctx: RunContext[AgentDepsT]) -> AbstractCapability[AgentDepsT] | None:
        produced = factory(ctx)
        resolved = await produced if isawaitable(produced) else produced
        return None if resolved is None else _strip_approval_handler(resolved)

    return _filtered


def _without_approval_handlers(
    capabilities: Sequence[AgentCapability[AgentDepsT]],
) -> tuple[AgentCapability[AgentDepsT], ...]:
    result: list[AgentCapability[AgentDepsT]] = []
    for cap in capabilities:
        if callable(cap):
            result.append(_wrap_capability_factory(cap))
        elif (kept := _strip_approval_handler(cap)) is not None:
            result.append(kept)
    return tuple(result)


async def _session_config(
    session: ACPSession,
    *,
    store: SettingsStore,
    connect_mcp_servers: bool = False,
    configured_capabilities: Sequence[AgentCapability[None]] = (),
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
            toolsets = _connect_mcp_servers(session.mcp_servers, folder)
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
        # Filter out plugin ApprovalHandlers so the ACP client remains the sole approval boundary.
        plugin_capabilities = _without_approval_handlers(loader.run_capabilities())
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
    return PaxACPAgent(
        agent,
        # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
        name=agent_name(),
        version=installed().version,
        session_config=lambda session: _session_config(
            session,
            store=store,
            connect_mcp_servers=effective.acp_connect_client_mcp_servers,
            configured_capabilities=configured_capabilities,
        ),
        prompt_capabilities=composed.prompt_capabilities,
        mcp_capabilities=composed.mcp_capabilities,
        tool_presenter=composed.tool_presenter,
        models=composed.models,
        usage_limits=usage_limits,
        commands=composed.commands,
        usage_builder=composed.usage,
        context_window=lambda selected: _context_window(store, selected or model),
    )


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
    explicit_models_setting = 'acp.models' in await to_thread.run_sync(store.overrides)
    if stock:
        effective = settings if settings is not None else await to_thread.run_sync(store.load)
        composed = _compose_surface(
            (),
            settings=effective,
            store=store,
            default_model=model,
            explicit_models_setting=explicit_models_setting,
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
                await adapter.close_background_tasks()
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
            store=store,
            default_model=model,
            explicit_models_setting=explicit_models_setting,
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
            await adapter.close_background_tasks()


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
