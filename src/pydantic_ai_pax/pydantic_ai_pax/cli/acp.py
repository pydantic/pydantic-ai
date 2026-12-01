"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, nullcontext
from contextvars import ContextVar
from functools import partial
from pathlib import Path

import acp
from acp import schema
from anyio import CancelScope, to_thread
from rich.console import Console

from pydantic_ai.agent import AbstractAgent
from pydantic_ai.agent.wrapper import WrapperAgent
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, Capability, DynamicCapability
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
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.chains import chain_name
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.resolver import ModelResolver
from pydantic_ai_pax.plugins import SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, ProcessPlugins, handling
from pydantic_ai_pax.runtime.permissions import KeepDelegatesChecked
from pydantic_ai_pax.runtime.session import (
    ModelDefaults,
    SavedContextWindows,
    SelectionFallback,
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


class _SessionAgent(WrapperAgent[None, str]):
    """Dispatches each ACP prompt to that session's bound `StockAgent` via a `ContextVar`.

    Workaround while harness's `PydanticAIACPAgent` accepts a single agent and reads `self._agent` only inside
    `prompt()`; once `ACPSessionConfig` supports a per-session agent
    (https://github.com/pydantic/pydantic-ai/issues/15766), `_ManagedPaxACPAgent` can drop this wrapper.
    """

    def __init__(
        self, fallback: AbstractAgent[None, str], current: ContextVar[AbstractAgent[None, str] | None]
    ) -> None:
        self._fallback = fallback
        self._current = current

    @property
    def wrapped(self) -> AbstractAgent[None, str]:
        return self._current.get() or self._fallback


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


class _ManagedPaxACPAgent(PaxACPAgent):
    """`PaxACPAgent` that dispatches each prompt to its session's bound agent and live-session context."""

    def __init__(
        self,
        fallback: AbstractAgent[None, str],
        *,
        session_context: Callable[[str], tuple[AbstractAgent[None, str] | None, LiveRuntime | None]],
        on_close: Callable[[str], Awaitable[None]],
        name: str,
        version: str,
        session_config: Callable[[ACPSession], Awaitable[ACPSessionConfig[None]]] | None = None,
        prompt_capabilities: schema.PromptCapabilities | None = None,
        models: Sequence[str] | None = None,
        usage_limits: UsageLimits | None = None,
    ) -> None:
        self._current_agent: ContextVar[AbstractAgent[None, str] | None] = ContextVar('pax_acp_agent', default=None)
        super().__init__(
            _SessionAgent(fallback, self._current_agent),
            name=name,
            version=version,
            session_config=session_config,
            prompt_capabilities=prompt_capabilities,
            models=models,
            usage_limits=usage_limits,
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
        with handling(live_session) if live_session is not None else nullcontext():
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
    session: ACPSession, *, store: SettingsStore, configured: Sequence[AgentCapability[None]] = ()
) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. The MCP servers a client offers are not connected yet; stderr names them.
    If a loaded plugin already supplies a workspace, it is kept instead of replacing it with a local workspace.
    """
    folder = Path(session.cwd)
    trust = await to_thread.run_sync(lambda: WorkspaceTrust.saved(store, folder))
    if (notice := undecided_notice(trust)) is not None:
        print(notice, file=sys.stderr)
    if session.mcp_servers:
        names = ', '.join(server.name for server in session.mcp_servers)
        print(f'The MCP servers the client offered are not connected: {names}.', file=sys.stderr)
    workspace: AgentCapability[None] | None = local_workspace(configured, folder, authority=trust.authority)
    capabilities: list[AbstractCapability[None]] = [_as_capability(workspace)] if workspace is not None else []
    return ACPSessionConfig(deps=None, capabilities=capabilities)


def _model_settings(store: SettingsStore, loader: SessionPlugins[None], name: str) -> ModelSettings | None:
    from pydantic_ai_pax.models.model_settings import model_settings_from_json

    return model_settings_from_json(store.model_settings(name), model=loader.settings_model(name)).to_model_settings()


async def _open_session_agent(
    session: ACPSession,
    *,
    process: ProcessPlugins[None],
    store: SettingsStore,
    console: Console,
    effective: Settings,
    session_settings: Settings,
    template: StockAgent[None, str],
    model_name: str | None,
) -> tuple[StockAgent[None, str], SessionPlugins[None], AsyncExitStack, ACPSessionConfig[None]]:
    """Load per-session plugins rooted at `session.cwd`, bind them onto a `StockAgent`, and return its ACP config."""
    folder = Path(session.cwd).resolve()
    models = ModelResolver(console=console, store=store, pool_accounts=lambda: effective.pool_accounts)
    loader: SessionPlugins[None]
    model_defaults = ModelDefaults[None](lambda name: _model_settings(store, loader, name))
    loader = SessionPlugins[None](
        process=process,
        console=console,
        commands=Commands(workspace=lambda: folder),
        session_start=lambda: SessionStart(agent=template, settings=session_settings),
        setting=lambda key: effective.model_dump(mode='json', include={SETTING_FIELDS[key]})[SETTING_FIELDS[key]],
        workspace=lambda: folder,
        resolve_model=models.resolve,
        model_settings=model_defaults.defaults,
        settings_overrides=None if effective.acp_sub_agents else {'coder': {'sub_agents': False}},
    )
    models.plugins = loader.model_providers
    permissions = Permissions[None]('read-only')
    stack = AsyncExitStack()
    try:
        await loader.load_all(exclude=('ask_user',))
        plugin_capabilities = loader.run_capabilities()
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
        ]
        session_agent = template.with_plugins(bound, model=selected_model)
        await stack.enter_async_context(session_agent)
        config = await _session_config(session, store=store, configured=plugin_capabilities)
    except BaseException:
        with CancelScope(shield=True):
            await stack.aclose()
            await loader.close('error')
        raise
    return session_agent, loader, stack, config


_PROMPT_CAPABILITIES = schema.PromptCapabilities(embedded_context=True)


async def _advertised_models(model: Model | str | None, *, store: SettingsStore) -> tuple[str, ...] | None:
    """Selectable models for ACP's `model` config option: the configured model first, then saved non-chain models.

    Returns `None` for a `Model` instance or a `chain:` selection, so ACP does not override the launch selection
    with the first saved non-chain model.
    """
    if isinstance(model, Model) or (isinstance(model, str) and chain_name(model) is not None):
        return None
    saved = await to_thread.run_sync(store.models)
    candidates = (model, *saved) if model is not None else saved
    advertised = tuple(dict.fromkeys(name for name in candidates if chain_name(name) is None))
    return advertised or None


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
    loads the user's enabled, drop-in, and `-x` plugins (excluding `ask_user`, and without reading
    `.clai/settings.json`), applying their capabilities and model providers, with `coder`'s `sub_agents`
    governed by the user-only `acp.sub_agents` setting (off by default while delegated approvals cannot reach
    an ACP client). Pass `stock=True` to opt out and serve `open_stock_agent` alone.

    File writes and shell commands from tools that declare a write `tool_kind` or are recognized by
    `shell_command()` are held for the client's approval; other tools from loaded plugins run without
    prompting, as in the shell. `KeepDelegatesChecked` refuses any delegate that would run without
    `Permissions('read-only')`.
    """
    # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
    name, version = agent_name(), installed().version
    advertised = await _advertised_models(model, store=store)
    if stock:
        async with open_stock_agent(
            workspace=workspace,
            model=model,
            capabilities=[Permissions[None]('read-only')],
            plugin_settings={'coder': {'sub_agents': False}},
        ) as agent:
            yield PaxACPAgent(
                agent,
                name=name,
                version=version,
                session_config=lambda session: _session_config(session, store=store),
                prompt_capabilities=_PROMPT_CAPABILITIES,
                models=advertised,
                usage_limits=usage_limits,
            )
        return

    if 'ask_user' in launch_plugins:
        raise ValueError('`ask_user` cannot run under `acp` (requires a terminal)')
    effective = (
        settings
        if settings is not None
        else await to_thread.run_sync(lambda: resolve_settings(store.overrides(), stored=True))
    )
    console = Console(file=sys.stderr, force_terminal=False)
    process = ProcessPlugins[None](store=store, builtin=STOCK_PLUGINS, launch=launch_plugins)
    if launch_plugins:
        process.check_launch({}, console=console)

    model_name = model if isinstance(model, str) else None
    session_settings = effective.model_copy(update={'model': model_name}) if model_name is not None else effective
    template = StockAgent(
        model if isinstance(model, Model) else None,
        deps_type=type(None),
        output_type=str,
        capabilities=[],
    )
    sessions: dict[str, tuple[StockAgent[None, str], SessionPlugins[None], AsyncExitStack]] = {}

    async def close_session(session_id: str) -> None:
        if (entry := sessions.pop(session_id, None)) is not None:
            _agent, loader, stack = entry
            with CancelScope(shield=True):
                await stack.aclose()
                await loader.close('exit')

    async def build_session(session: ACPSession) -> ACPSessionConfig[None]:
        await close_session(session.session_id)
        session_agent, loader, stack, config = await _open_session_agent(
            session,
            process=process,
            store=store,
            console=console,
            effective=effective,
            session_settings=session_settings,
            template=template,
            model_name=model_name,
        )
        sessions[session.session_id] = (session_agent, loader, stack)
        return config

    def get_session_context(session_id: str) -> tuple[AbstractAgent[None, str] | None, LiveRuntime | None]:
        entry = sessions.get(session_id)
        return (entry[0], entry[1].live_session) if entry is not None else (None, None)

    reason: SessionEndReason = 'error'
    try:
        yield _ManagedPaxACPAgent(
            template,
            on_close=close_session,
            session_context=get_session_context,
            name=name,
            version=version,
            session_config=build_session,
            prompt_capabilities=_PROMPT_CAPABILITIES,
            models=advertised,
            usage_limits=usage_limits,
        )
        reason = 'exit'
    finally:
        with CancelScope(shield=True):
            for _agent, loader, stack in list(sessions.values()):
                await stack.aclose()
                await loader.close(reason)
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
