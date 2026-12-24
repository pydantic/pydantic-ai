"""`pax acp`: Pax served to an Agent Client Protocol client, such as an editor, on stdin and stdout.

stdout carries the protocol alone, so anything else Pax says goes to stderr.
"""

import asyncio
import io
import os
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TextIO

import acp
import acp.stdio
from acp import schema
from acp.experimental.v2 import schema as v2_schema
from anyio import CancelScope, Lock, to_thread
from pydantic import JsonValue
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
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits
from pydantic_ai_harness._ipython_code_mode_kinds import IPYTHON_RUN_CODE_KIND
from pydantic_ai_harness.experimental.acp import (
    ACPRouter,
    ACPSession,
    ACPSessionConfig,
    ACPv2Session,
    PydanticAIACPAgent,
    PydanticAIACPv2Agent,
    ToolCallPresentation,
    create_acp_router,
    default_coding_presenter,
)
from pydantic_ai_harness.permissions import PermissionRule, Permissions
from pydantic_ai_pax.builtin_plugins.coder import CoderSettings, operator_paths
from pydantic_ai_pax.builtin_plugins.repo_context import active_global_file_paths, with_codex_override
from pydantic_ai_pax.cli.install import agent_name, command_name
from pydantic_ai_pax.cli.self_update import installed
from pydantic_ai_pax.commands import Commands
from pydantic_ai_pax.config import SETTING_FIELDS, Settings, resolve_settings
from pydantic_ai_pax.config.builtins import STOCK_PLUGINS
from pydantic_ai_pax.config.hooks import PROJECT_HOOKS
from pydantic_ai_pax.config.managed import LoadedManaged, load_managed_settings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.models.accounts import account_settings
from pydantic_ai_pax.models.chains import chain_name, chains, settings_model
from pydantic_ai_pax.models.context_window import saved_context_window
from pydantic_ai_pax.models.model_settings import family_model_defaults, full_model_settings, live_model_overrides
from pydantic_ai_pax.models.resolver import CodexProviderHold, ModelResolver
from pydantic_ai_pax.plugins import SessionEndReason, SessionStart
from pydantic_ai_pax.plugins.loader import SessionPlugins
from pydantic_ai_pax.plugins.process_plugins import LiveRuntime, ProcessPlugins, handling
from pydantic_ai_pax.runtime.permissions import (
    PROTECTED_COMMANDS,
    KeepDelegatesChecked,
    managed_layer,
    protected_paths,
    without_interactive_handlers,
)
from pydantic_ai_pax.runtime.session import (
    EnteredModels,
    ModelDefaults,
    SavedContextWindows,
    SelectionFallback,
    SessionModels,
    StockAgent,
    enter_run_folder,
    local_workspace,
    requested_model,
    supplies_workspace,
)
from pydantic_ai_pax.runtime.stock_agent import open_stock_agent_plugins
from pydantic_ai_pax.runtime.strict_schemas import NON_STRICT_SCHEMAS
from pydantic_ai_pax.runtime.workspace_trust import WorkspaceTrust, local_workspace_roots, undecided_notice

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


_ACP_PERMISSION_RULES: tuple[PermissionRule[None], ...] = (
    PermissionRule(
        'ask',
        tools=lambda _ctx, tool_def: tool_def.tool_kind == IPYTHON_RUN_CODE_KIND.id,
        reason='Read-only mode asks before executing IPython code.',
    ),
)
"""Extra `Permissions` rules for `pax acp`: hold unsandboxed `IPythonCodeMode` execution for client approval."""


def _terminal_auth_description(name: str) -> str:
    return (
        f'Runs {name} --login to sign in to openai-codex, github-copilot, or claude-agent, then exits. For an API key '
        f'used as PROVIDER@PROFILE:MODEL, run {name} --login PROVIDER@PROFILE in a terminal.'
    )


def _read_only_permissions(
    store: SettingsStore, managed: LoadedManaged | None, *rules: PermissionRule[None]
) -> Permissions[None]:
    """`Permissions('read-only')` with the managed layer, asking every time before a change to Pax's or Git's settings."""
    return Permissions[None](
        'read-only',
        rules=rules,
        protected_paths=protected_paths(store, managed),
        protected_commands=PROTECTED_COMMANDS,
        **managed_layer(managed),
    )


class _SessionAgent(WrapperAgent[None, str]):
    """Dispatches each ACP prompt to that session's bound `StockAgent` via a `ContextVar`.

    Fails closed if accessed outside `prompt()`. Workaround while harness's ACP adapters accept a
    single agent and read `self._agent` only inside `prompt()` / its turn task; once `ACPSessionConfig`
    supports a per-session agent (https://github.com/pydantic/pydantic-ai/issues/15766),
    `_ManagedPaxACPAgent` and `_ManagedPaxACPv2Agent` can drop this wrapper.
    """

    def __init__(self, current: ContextVar[AbstractAgent[None, str] | None]) -> None:
        self._current = current

    @property
    def wrapped(self) -> AbstractAgent[None, str]:
        if (agent := self._current.get()) is None:
            raise RuntimeError('ACP session agent accessed outside an active prompt')
        return agent


class PaxACPAgent(PydanticAIACPAgent[None, str]):
    """Harness's ACP v1 adapter, offering Terminal Auth to a client that supports it.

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


@dataclass(frozen=True)
class _PreviewTarget:
    """How ACP tool-call previews map paths when a plugin supplies the session's workspace."""

    local_root: str | None
    """Single `LocalWorkspace` root to resolve relative paths against, or `None` for a non-local workspace."""


@dataclass(eq=False)
class _Turn:
    """A v2 prompt's turn task, holding the resources it was sent on open until it ends."""

    resources: '_SessionResources'
    task: asyncio.Task[None]

    def __post_init__(self) -> None:
        self.resources.turns.add(self)
        self.task.add_done_callback(self._ended)

    def _ended(self, _task: asyncio.Task[None]) -> None:
        self.resources.turns.discard(self)
        if not self.resources.turns and self.resources.on_idle is not None:
            self.resources.on_idle()


@dataclass
class _SessionResources:
    loader: SessionPlugins[None]
    stack: AsyncExitStack
    models: AsyncExitStack = field(default_factory=AsyncExitStack)
    turns: set[_Turn] = field(default_factory=set[_Turn])
    """v2 turns dispatched on these resources that have not ended, so they must stay open."""
    on_idle: Callable[[], None] | None = None
    """Called when the last of `turns` ends, once a resume has retired these resources."""

    async def close(self, reason: SessionEndReason) -> None:
        """Plugins can still resolve models during session teardown."""
        async with AsyncExitStack() as cleanup:
            cleanup.push_async_callback(self.models.aclose)
            cleanup.push_async_callback(self.loader.close, reason)
            cleanup.push_async_callback(self.stack.aclose)


@dataclass
class _RetiredResources:
    """Session resources a v2 resume replaced, which turns sent before it still run on (v1 cancels them)."""

    by_session: dict[str, list[_SessionResources]] = field(default_factory=dict[str, list[_SessionResources]])
    locks: dict[str, Lock] = field(default_factory=dict[str, Lock])
    closing: set[asyncio.Task[None]] = field(default_factory=set[asyncio.Task[None]])

    @asynccontextmanager
    async def rebuilding(
        self,
        session: ACPSession | ACPv2Session,
        sessions: dict[str, tuple[StockAgent[None, str], _SessionResources, _PreviewTarget | None]],
    ) -> AsyncGenerator[None]:
        """Rebuild a session's resources one request at a time.

        A v2 rebuild sets the current resources aside, puts them back if it fails, and otherwise retires them
        until the turns sent on them end.
        """
        session_id = session.session_id
        async with self.locks.setdefault(session_id, Lock()):
            entry = sessions.pop(session_id, None) if isinstance(session, ACPv2Session) else None
            try:
                yield
            except BaseException:
                if entry is not None:
                    sessions[session_id] = entry
                raise
            if entry is not None:
                await self.retire(session_id, entry[1])

    async def retire(self, session_id: str, resources: _SessionResources) -> None:
        if not resources.turns:
            with CancelScope(shield=True):
                await resources.close('exit')
            return
        self.by_session.setdefault(session_id, []).append(resources)
        resources.on_idle = partial(self.close_idle, session_id, resources)

    def close_idle(self, session_id: str, resources: _SessionResources) -> None:
        """Close retired resources whose last turn just ended."""
        retired = self.by_session[session_id]
        retired.remove(resources)
        if not retired:
            del self.by_session[session_id]
        task = asyncio.get_running_loop().create_task(resources.close('exit'))
        self.closing.add(task)
        task.add_done_callback(self.closing.discard)

    def forget(self, session_id: str) -> None:
        """Drop a closed session's lock; the harness cancels its turns first, which closes what they retired."""
        self.locks.pop(session_id, None)

    async def close_all(self) -> None:
        """Wait for retired resources still closing."""
        with CancelScope(shield=True):
            await asyncio.gather(*self.closing)


def _preview_target(configured: Sequence[AgentCapability[None]], folder: Path) -> _PreviewTarget | None:
    """Return the preview mapping for a plugin-supplied workspace, or `None` when using `session.cwd`."""
    if not supplies_workspace(configured, include_dynamic=False):
        return None
    roots = local_workspace_roots(configured)
    if len(roots) == 1:
        root = str(Path(next(iter(roots))).resolve())
        return None if root == str(folder) else _PreviewTarget(local_root=root)
    return _PreviewTarget(local_root=None)


def _resolve_in_root(path: str, root: str) -> str | None:
    if os.path.isabs(path):
        return path
    resolved = os.path.normpath(os.path.join(root, path))
    relative = os.path.relpath(resolved, os.path.normpath(root))
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return None
    return resolved


def _remap_content(
    item: (
        schema.ContentToolCallContent
        | schema.FileEditToolCallContent
        | schema.TerminalToolCallContent
        | schema.ToolCallContentSession
    ),
    root: str,
) -> (
    schema.ContentToolCallContent
    | schema.FileEditToolCallContent
    | schema.TerminalToolCallContent
    | schema.ToolCallContentSession
    | None
):
    # `default_coding_presenter` only emits `FileEditToolCallContent` today; keep other content items unchanged.
    if not isinstance(item, schema.FileEditToolCallContent):  # pragma: no cover
        return item
    resolved = _resolve_in_root(item.path, root)
    return None if resolved is None else item.model_copy(update={'path': resolved})


def _present_for_workspace(call: ToolCallPart, target: _PreviewTarget | None) -> ToolCallPresentation | None:
    """Adjust `default_coding_presenter` paths for a plugin-supplied workspace before harness absolutizes them."""
    presentation = default_coding_presenter(call)
    if presentation is None or target is None:
        return presentation
    if target.local_root is None:
        content = tuple(item for item in presentation.content if not isinstance(item, schema.FileEditToolCallContent))
        title = f'[plugin workspace] {presentation.title}' if presentation.title else None
        return replace(presentation, title=title, locations=(), content=content)
    root = target.local_root
    locations = tuple(
        loc.model_copy(update={'path': resolved})
        for loc in presentation.locations
        if (resolved := _resolve_in_root(loc.path, root)) is not None
    )
    content = tuple(remapped for item in presentation.content if (remapped := _remap_content(item, root)) is not None)
    return replace(presentation, locations=locations, content=content)


class _ManagedPaxACPAgent(PaxACPAgent):
    """`PaxACPAgent` that dispatches each prompt to its session's bound agent and live-session context."""

    def __init__(
        self,
        *,
        session_context: Callable[
            [str], tuple[AbstractAgent[None, str], LiveRuntime, _PreviewTarget | None, _SessionResources]
        ],
        on_close: Callable[[str], Awaitable[None]],
        name: str,
        version: str,
        session_config: Callable[[ACPSession], Awaitable[ACPSessionConfig[None]]] | None = None,
        prompt_capabilities: schema.PromptCapabilities | None = None,
        models: Sequence[str] | None = None,
        usage_limits: UsageLimits | None = None,
    ) -> None:
        self._current_agent: ContextVar[AbstractAgent[None, str] | None] = ContextVar('pax_acp_agent', default=None)
        self._current_preview: ContextVar[_PreviewTarget | None] = ContextVar('pax_acp_preview', default=None)
        super().__init__(
            _SessionAgent(self._current_agent),
            name=name,
            version=version,
            session_config=session_config,
            prompt_capabilities=prompt_capabilities,
            tool_presenter=lambda call: _present_for_workspace(call, self._current_preview.get()),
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
        agent, live_session, preview_target, _resources = self._session_context(session_id)
        agent_token = self._current_agent.set(agent)
        preview_token = self._current_preview.set(preview_target)
        with handling(live_session):
            try:
                return await super().prompt(session_id=session_id, prompt=prompt, **kwargs)
            finally:
                self._current_preview.reset(preview_token)
                self._current_agent.reset(agent_token)

    async def close_session(self, session_id: str, **kwargs: object) -> schema.CloseSessionResponse | None:
        response = await super().close_session(session_id, **kwargs)
        await self._on_close(session_id)
        return response


class _ManagedPaxACPv2Agent(PaxACPv2Agent):
    """`PaxACPv2Agent` that dispatches each prompt task to its session's bound agent and live-session context."""

    def __init__(
        self,
        *,
        session_context: Callable[
            [str], tuple[AbstractAgent[None, str], LiveRuntime, _PreviewTarget | None, _SessionResources]
        ],
        on_close: Callable[[str], Awaitable[None]],
        name: str,
        version: str,
        session_config: Callable[[ACPv2Session], Awaitable[ACPSessionConfig[None]]] | None = None,
        prompt_capabilities: schema.PromptCapabilities | None = None,
        models: Sequence[str] | None = None,
        usage_limits: UsageLimits | None = None,
    ) -> None:
        self._current_agent: ContextVar[AbstractAgent[None, str] | None] = ContextVar('pax_acp_v2_agent', default=None)
        self._current_preview: ContextVar[_PreviewTarget | None] = ContextVar('pax_acp_v2_preview', default=None)
        self._dispatching: ContextVar[_SessionResources | None] = ContextVar('pax_acp_v2_dispatching', default=None)
        super().__init__(
            _SessionAgent(self._current_agent),
            name=name,
            version=version,
            session_config=session_config,
            prompt_capabilities=prompt_capabilities,
            tool_presenter=lambda call: _present_for_workspace(call, self._current_preview.get()),
            models=models,
            usage_limits=usage_limits,
        )
        self._session_context = session_context
        self._on_close = on_close

    async def prompt(
        self,
        session_id: str,
        prompt: list[
            v2_schema.TextContentBlock
            | v2_schema.ImageContentBlock
            | v2_schema.AudioContentBlock
            | v2_schema.ResourceContentBlock
            | v2_schema.EmbeddedResourceContentBlock
            | v2_schema.SkillContentBlock
            | v2_schema.OtherContentBlock
        ],
        idempotency_key: str | None = None,
        **kwargs: object,
    ) -> v2_schema.PromptResponse:
        # `super().prompt(...)` spawns the background turn task with `asyncio.create_task`, which
        # snapshots all three ContextVars (`_current_agent`, `_current_preview`, and `handling()`).
        agent, live_session, preview_target, resources = self._session_context(session_id)
        agent_token = self._current_agent.set(agent)
        preview_token = self._current_preview.set(preview_target)
        dispatching_token = self._dispatching.set(resources)
        with handling(live_session):
            try:
                return await super().prompt(
                    session_id=session_id, prompt=prompt, idempotency_key=idempotency_key, **kwargs
                )
            finally:
                self._dispatching.reset(dispatching_token)
                self._current_preview.reset(preview_token)
                self._current_agent.reset(agent_token)

    def on_turn_started(self, session_id: str, task: asyncio.Task[None]) -> None:
        """Hold the resources the turn was sent on open until it ends; the base `prompt` calls it inside ours."""
        resources = self._dispatching.get()
        assert resources is not None
        _Turn(resources, task)

    async def close_session(self, session_id: str, **kwargs: object) -> v2_schema.CloseSessionResponse:
        response = await super().close_session(session_id, **kwargs)
        await self._on_close(session_id)
        return response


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
    session: ACPSession | ACPv2Session,
    *,
    store: SettingsStore,
    coder: CoderSettings,
    configured: Sequence[AgentCapability[None]] = (),
    global_file_paths: Sequence[str] = (),
) -> ACPSessionConfig[None]:
    """Root a session's tools at the folder the client opened, with the trust you gave that folder before.

    As in the terminal app, vendored code, git submodules and `workspace.untrusted_paths` get no authority there.

    Pax does not put its trust question to an ACP client, so, as with `pax -p`, a folder you never decided about
    stays untrusted, and stderr says so. The MCP servers a client offers are not connected yet; stderr names them.
    If a loaded plugin already supplies a workspace, it is kept instead of replacing it with a local workspace.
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

    async def workspace(ctx: RunContext[None]) -> AbstractCapability[None] | None:
        # Built each turn, so a `workspace.untrusted_paths` you change applies from the next prompt. Your own files, from
        # the settings of the `coder` plugin the session loaded, stay `'operator'` in an untrusted folder unless one
        # holds them.
        # For `workspace_authority` and Review, as `Session` sets it in the terminal.
        path_authority = await enter_run_folder(
            resolved,
            trust.authority,
            global_files=global_file_paths,
            untrusted=lambda: store.load().workspace_untrusted_paths,
            trust=trust,
            working_dir=folder,
            operator_trust=trust,
            operator_paths=operator_paths(coder, home=Path.home()),
        )
        local: AgentCapability[None] | None = local_workspace(
            configured, folder, authority=trust.authority, path_authority=path_authority
        )
        if local is None:
            return None
        assert not callable(local)
        return await local.for_run(ctx) if type(local) is DynamicCapability else local

    return ACPSessionConfig(deps=None, capabilities=[DynamicCapability[None](workspace)])


@dataclass
class _SavedModelOverrides(AbstractCapability[None]):
    """Saved `/model settings` overrides for the requested model, innermost so they win over plugin capabilities."""

    overrides: Callable[[str], ModelSettings]

    def get_ordering(self) -> CapabilityOrdering:
        return CapabilityOrdering(position='innermost', wrapped_by=[AbstractCapability])

    def get_model_settings(self) -> Callable[[RunContext[None]], ModelSettings]:
        return lambda ctx: self.overrides(requested_model(ctx))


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


async def _open_session_agent(
    session: ACPSession | ACPv2Session,
    *,
    process: ProcessPlugins[None],
    store: SettingsStore,
    console: Console,
    effective: Settings,
    session_settings: Settings,
    template: StockAgent[None, str],
    model_name: str | None,
    managed: LoadedManaged | None,
    codex: CodexProviderHold,
) -> tuple[StockAgent[None, str], _SessionResources, ACPSessionConfig[None], _PreviewTarget | None]:
    """Load per-session plugins rooted at `session.cwd`, bind them onto a `StockAgent`, and return its ACP config."""
    folder = Path(session.cwd).resolve()
    models = ModelResolver(
        console=console,
        store=store,
        settings=lambda: effective,
        codex_providers=codex.providers,
        hold_codex_provider=codex.hold,
        release_codex_provider=codex.release,
    )
    accounts = partial(account_settings, effective.accounts)
    loader: SessionPlugins[None]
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
        expand_model=models.expand,
        model_settings=lambda name: full_model_settings(
            store,
            name,
            account=accounts(name),
            settings_as=loader.settings_model(settings_model(chains(store, effective), name)),
        ),
        settings_overrides=None if effective.acp_sub_agents else {'coder': {'sub_agents': False}},
    )
    models.plugins = loader.model_providers
    permissions = _read_only_permissions(store, managed, *_ACP_PERMISSION_RULES)
    resources = _SessionResources(loader, AsyncExitStack())
    try:
        await loader.load_all(exclude=tuple(_EXCLUDED_PLUGINS))
        # Drop ApprovalHandler and AskUser capabilities, and mask approvals on other HandleDeferredToolCalls
        # so held writes/commands always reach the ACP client while plugin CallDeferred handlers still work.
        plugin_capabilities = without_interactive_handlers(loader.run_capabilities())
        expanded = await models.expand(model_name) if model_name is not None else []
        selected_model = expanded[0] if expanded else model_name
        launched = {model_name, *expanded}
        model_defaults = ModelDefaults[None](
            lambda name: family_model_defaults(
                store, model_name if name in launched else name, account_settings=accounts
            )(name)
        )
        bound: list[AgentCapability[None]] = [
            *plugin_capabilities,
            permissions,
            KeepDelegatesChecked[None](permissions=permissions),
            NON_STRICT_SCHEMAS,
            SessionModels[None](EnteredModels(models.resolve, resources.models)),
            *([] if len(expanded) <= 1 else [SelectionFallback[None](*expanded)]),
            *([] if not effective.instructions else [Capability[None](instructions=effective.instructions)]),
            SavedContextWindows[None](partial(saved_context_window, store)),
            model_defaults,
            _SavedModelOverrides(_acp_model_overrides(store, model_name)),
        ]
        session_agent = template.with_plugins(bound, model=selected_model)
        await resources.stack.enter_async_context(session_agent)
        config = await _session_config(
            session,
            store=store,
            # Your own files come from the `coder` settings this session loaded, as in the terminal app.
            coder=loader.loaded_settings(CoderSettings) or CoderSettings(),
            configured=plugin_capabilities,
            global_file_paths=active_global_file_paths(loader.loaded_plugins()),
        )
        preview_target = _preview_target(plugin_capabilities, folder)
    except BaseException:
        with CancelScope(shield=True):
            await resources.close('error')
        raise
    return session_agent, resources, config, preview_target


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


def _validate_launch_plugins(launch_plugins: Sequence[str]) -> None:
    for plugin_name in launch_plugins:
        if (excluded_reason := _EXCLUDED_PLUGINS.get(plugin_name)) is not None:
            raise ValueError(f'`{plugin_name}` cannot run under `acp` ({excluded_reason})')


def _lookup_session(
    sessions: dict[str, tuple[StockAgent[None, str], _SessionResources, _PreviewTarget | None]],
    session_id: str,
) -> tuple[AbstractAgent[None, str], LiveRuntime, _PreviewTarget | None, _SessionResources]:
    entry = sessions.get(session_id)
    if entry is None:
        # Same -32002 harness's adapter raises for an unknown session; its helper is private.
        raise acp.RequestError(-32002, 'Resource not found', {'sessionId': session_id})
    return entry[0], entry[1].loader.live_session, entry[2], entry[1]


async def _close_all_sessions(
    sessions: dict[str, tuple[StockAgent[None, str], _SessionResources, _PreviewTarget | None]],
    reason: SessionEndReason,
) -> None:
    with CancelScope(shield=True):
        async with AsyncExitStack() as cleanup:
            for _agent, resources, _preview in list(sessions.values()):
                cleanup.push_async_callback(resources.close, reason)
            sessions.clear()


def _saved_global_file_paths(store: SettingsStore) -> tuple[str, ...]:
    """Saved user-global instruction paths for `pax acp --stock`, honoring `/set` and saved `repo_context` opt-outs."""
    for plugin in store.plugins():
        if plugin.id == 'repo_context' and (not plugin.enabled or plugin.settings.get('global_files') is False):
            return ()
    # With the Codex override beside its global file, as `repo_context` loads them, so the workspace authorizes both.
    return with_codex_override(store.load().repo_context_global_file_paths)


@asynccontextmanager
async def _open_stock_acp_router(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    name: str,
    version: str,
    advertised: tuple[str, ...] | None,
    managed: LoadedManaged | None,
) -> AsyncGenerator[ACPRouter]:
    global_file_paths = await to_thread.run_sync(_saved_global_file_paths, store)
    acp_settings: dict[str, JsonValue] = {'repo_context.global_file_paths': [*global_file_paths]}
    async with open_stock_agent_plugins(
        workspace=workspace,
        model=model,
        capabilities=[_read_only_permissions(store, managed)],
        plugin_settings={'coder': {'sub_agents': False}, 'repo_context': {'global_files': bool(global_file_paths)}},
        setting=acp_settings.__getitem__,
    ) as (agent, plugins):
        coder = plugins.loaded_settings(CoderSettings) or CoderSettings()
        router = create_acp_router(
            agent,
            name=name,
            version=version,
            session_config=lambda session: _session_config(
                session, store=store, coder=coder, global_file_paths=global_file_paths
            ),
            # Pass native v2_session_config so v2 `OtherMcpServer` entries reach `_session_config`'s
            # stderr notice instead of being dropped by the v1 MCP bridge.
            v2_session_config=lambda session: _session_config(
                session, store=store, coder=coder, global_file_paths=global_file_paths
            ),
            prompt_capabilities=_PROMPT_CAPABILITIES,
            models=advertised,
            usage_limits=usage_limits,
            v1_agent_cls=PaxACPAgent,
            v2_agent_cls=PaxACPv2Agent,
        )
        try:
            yield router
        finally:
            await router.aclose()


@asynccontextmanager
async def open_acp_router(
    *,
    workspace: Path,
    model: Model | str | None,
    store: SettingsStore,
    usage_limits: UsageLimits,
    settings: Settings | None = None,
    stock: bool = False,
    launch_plugins: Sequence[str] = (),
) -> AsyncGenerator[ACPRouter]:
    """Dual-stack ACP v1/v2 router over Pax, open until the context exits.

    `workspace` is where `pax acp` started; each session loads its own `SessionPlugins` rooted at the folder
    the client opens (`session.cwd`) and closes it on `session/close` or when this context exits. By default,
    loads the user's enabled, drop-in, and `-x` plugins (excluding `ask_user` and `project_hooks`, and without reading
    `.pax/settings.json`), applying their capabilities and model providers, with `coder`'s `sub_agents`
    governed by the user-only `acp.sub_agents` setting (off by default while delegated approvals cannot reach
    an ACP client). Pass `stock=True` to opt out and serve `open_stock_agent` alone.

    File writes, shell commands (tools declaring a write `tool_kind` or recognized by `shell_command()`), and
    `IPythonCodeMode` `run_code` calls are held for the client's approval; other tools from loaded plugins run
    without prompting, as in the shell. `KeepDelegatesChecked` refuses any delegate that would run without
    `Permissions('read-only')`. The managed settings file's `max_mode` and `managed_rules` apply as in the shell.
    """
    # The agent's identity, which a distribution of Pax replaces; the command that opens it may differ.
    name, version = agent_name(), installed().version
    advertised = await _advertised_models(model, store=store)
    managed = await to_thread.run_sync(load_managed_settings)
    if stock:
        if launch_plugins:
            raise ValueError('--stock cannot be combined with launch_plugins')
        async with _open_stock_acp_router(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=usage_limits,
            name=name,
            version=version,
            advertised=advertised,
            managed=managed,
        ) as router:
            yield router
        return

    _validate_launch_plugins(launch_plugins)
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
    acp_updates: dict[str, object] = {'permissions': 'read-only'}
    if model_name is not None:
        acp_updates['model'] = model_name
    session_settings = effective.model_copy(update=acp_updates)
    template = StockAgent(
        model if isinstance(model, Model) else None,
        deps_type=type(None),
        output_type=str,
        capabilities=[],
    )
    sessions: dict[str, tuple[StockAgent[None, str], _SessionResources, _PreviewTarget | None]] = {}
    retired = _RetiredResources()
    # One Codex provider per account for the whole server, so concurrent sessions refresh its rotating tokens once.
    codex = CodexProviderHold({})

    async def close_resources(session_id: str) -> None:
        if (entry := sessions.pop(session_id, None)) is not None:
            _agent, resources, _preview = entry
            with CancelScope(shield=True):
                await resources.close('exit')

    async def close_session(session_id: str) -> None:
        with CancelScope(shield=True):
            async with retired.locks.setdefault(session_id, Lock()):
                await close_resources(session_id)
            retired.forget(session_id)

    async def build_session(session: ACPSession | ACPv2Session) -> ACPSessionConfig[None]:
        async with retired.rebuilding(session, sessions):
            if not isinstance(session, ACPv2Session):
                await close_resources(session.session_id)
            session_agent, resources, config, preview_target = await _open_session_agent(
                session,
                process=process,
                store=store,
                console=console,
                effective=effective,
                session_settings=session_settings,
                template=template,
                model_name=model_name,
                managed=managed,
                codex=codex,
            )
            sessions[session.session_id] = (session_agent, resources, preview_target)
        return config

    session_context = partial(_lookup_session, sessions)
    router = ACPRouter(
        v1=lambda _conn: _ManagedPaxACPAgent(
            on_close=close_session,
            session_context=session_context,
            name=name,
            version=version,
            session_config=build_session,
            prompt_capabilities=_PROMPT_CAPABILITIES,
            models=advertised,
            usage_limits=usage_limits,
        ),
        v2=lambda _conn: _ManagedPaxACPv2Agent(
            on_close=close_session,
            session_context=session_context,
            name=name,
            version=version,
            session_config=build_session,
            prompt_capabilities=_PROMPT_CAPABILITIES,
            models=advertised,
            usage_limits=usage_limits,
        ),
    )

    reason: SessionEndReason = 'error'
    async with codex:
        try:
            yield router
            reason = 'exit'
        finally:
            with CancelScope(shield=True):
                await router.aclose()
            await retired.close_all()
            await _close_all_sessions(sessions, reason)


@contextmanager
def _protocol_stdout() -> Generator[TextIO | None]:
    """Reserve original stdout for ACP JSON-RPC and redirect `sys.stdout` and fd 1 to stderr.

    Keeps plugin `print()` calls and inherited child-process stdout off the protocol stream. Returns
    `None` on Windows or when stdout/stderr lack real OS file descriptors (such as in-process capture
    streams).
    """
    if sys.platform == 'win32':  # pragma: no cover
        yield None
        return
    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, io.UnsupportedOperation):
        yield None
        return
    sys.stdout.flush()
    with ExitStack() as stack:
        protocol_fd = os.dup(stdout_fd)
        stack.callback(os.close, protocol_fd)
        protocol_out = stack.enter_context(os.fdopen(protocol_fd, 'w', encoding='utf-8', closefd=False))
        restore_fd = os.dup(stdout_fd)
        stack.callback(os.close, restore_fd)
        os.dup2(stderr_fd, stdout_fd)
        stack.callback(os.dup2, restore_fd, stdout_fd)
        stack.callback(setattr, sys, 'stdout', sys.stdout)
        sys.stdout = sys.stderr
        stack.callback(lambda: sys.stdout.flush())
        yield protocol_out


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
    """Serve Pax over dual-stack ACP v1/v2 on stdin and stdout until the client disconnects."""
    with _protocol_stdout() as protocol_out:
        async with open_acp_router(
            workspace=workspace,
            model=model,
            store=store,
            usage_limits=usage_limits,
            settings=settings,
            stock=stock,
            launch_plugins=launch_plugins,
        ) as router:
            if protocol_out is None:
                await router.run()
                return
            sys.stdout = protocol_out
            try:
                output_stream, input_stream = await acp.stdio.stdio_streams()
            finally:
                sys.stdout = sys.stderr
            await router.run(input_stream=input_stream, output_stream=output_stream)
