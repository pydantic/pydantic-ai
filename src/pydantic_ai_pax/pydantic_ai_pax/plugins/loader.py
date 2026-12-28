"""One live session's plugins: load, unload, and reload them, between turns or during one.

What every session shares, the declarations, the change lock, and process-scoped plugins, is in
`process_plugins.py`. Discarding a host unloads its plugin.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Mapping, Sequence
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from inspect import isfunction
from itertools import groupby
from pathlib import Path
from types import ModuleType
from typing import Generic, Literal, TypeGuard, cast
from uuid import uuid4

from anyio import CancelScope, fail_after, to_thread
from anyio.lowlevel import checkpoint
from pydantic import BaseModel, JsonValue, ValidationError
from rich.console import Console, RenderableType

from pydantic_ai.capabilities import (
    AbstractCapability,
    AgentCapability,
    Capability,
    CombinedCapability,
    DynamicCapability,
    Hooks,
    WrapperCapability,
)
from pydantic_ai.messages import BinaryContent, CapabilityLoadDeltaPart, ModelRequest
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.toolsets import AbstractToolset, CombinedToolset, FunctionToolset
from pydantic_ai_harness.ask_user import AskUserRequest, AskUserResponse
from pydantic_ai_pax.commands import SESSION_PLUGINS_USAGE, Command, Commands, added_plugin
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.features import CAPABILITY_REQUIREMENTS
from pydantic_ai_pax.config.plugin_requirements import (
    Requirements,
    apply_requirements,
    ignored_notice,
    stored_requirements,
    withheld,
)
from pydantic_ai_pax.config.settings_store import SettingsStore, canonical_plugin_declarations, canonical_plugin_id
from pydantic_ai_pax.mcp.tokens import OAuthSignIn, account as token_account
from pydantic_ai_pax.models.profiles import provider_of
from pydantic_ai_pax.pkce import PKCESignIn
from pydantic_ai_pax.plugins import (
    _HANDLERS,  # pyright: ignore[reportPrivateUsage] -- same package
    BackgroundWork,
    ComposerAnswerer,
    Conversation,
    ConversationChanged,
    ConversationDeleted,
    DepsT,
    ForkInfo,
    FullScreen,
    HostEvent,
    LoadedPlugin,
    ModelProvider,
    ModelT,
    NoSettings,
    Plugin,
    PluginError,
    PluginHost,
    PluginInfo,
    PluginLoadFailed,
    PluginLogin,
    PluginOrigin,
    PluginSettingsError,
    PluginStatus,
    Renderer,
    ResultT,
    SendInput,
    SessionCatalog,
    SessionEnd,
    SessionEndReason,
    SessionStart,
    SessionStartReason,
    SidePanel,
    TaskCatalog,
    TaskRenderer,
    Transcript,
    TranscriptBlock,
    TurnStart,
    _no_prompt,  # pyright: ignore[reportPrivateUsage] -- same package
    _no_shell,  # pyright: ignore[reportPrivateUsage] -- same package
    bare_screen,
    collect,
)
from pydantic_ai_pax.plugins.appended_instructions import AppendedInstructions, is_plain
from pydantic_ai_pax.plugins.compatibility import (
    AGENT_OWNER,
    INCLUDED,
    SOLE_CONTEXT,
    Binds,
    agent_skip_notice,
    binds,
    filter_yielded,
    included_by,
    parts,
    yielded_to,
)
from pydantic_ai_pax.plugins.describe import describe
from pydantic_ai_pax.plugins.factories import (
    CapabilitySettingsError,
    build,
    credentials,
    forget_file,
    scope,
    settings_capability,
    shapes_context,
)
from pydantic_ai_pax.plugins.git import ADD_USAGE, CHECKOUTS_DIR, checkout_dir, install_git_plugin
from pydantic_ai_pax.plugins.keys import KeySlot
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.plugins.process_plugins import (
    DeclaredPlugin,
    HostBinding,
    LiveRuntime,
    ProcessPlugins,
    PromptInputs,
    handling,
)
from pydantic_ai_pax.plugins.sign_in import SignInMethod
from pydantic_ai_pax.runtime.capability_guard import CapabilitySetupError, PluginGuard
from pydantic_ai_pax.runtime.prompt_plugins import PromptPlugins, saved_prompt_plugins
from pydantic_ai_pax.runtime.server_failures import ServerFailures
from pydantic_ai_pax.runtime.session import agent_capabilities
from pydantic_ai_pax.ui import telemetry
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.spinners import Spinner
from pydantic_ai_pax.ui.rendering.status import Status, StatusSegment
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text
from pydantic_ai_pax.ui.terminal_osc import TerminalTitleState

_LOGGER = logging.getLogger(__name__)

FAILED_SESSION_END_TIMEOUT = 5.0
"""Seconds a plugin that failed to load may spend in `on_session_end` before loading continues without it."""
TURN_NOTICE = 'The running turn keeps the plugins it started with; the agent sees the change on the next prompt.'


@dataclass(kw_only=True)
class PluginEntry(DeclaredPlugin, Generic[DepsT]):
    """One `/plugins` row: the saved declaration plus what is loaded right now."""

    loaded: LoadedPlugin[DepsT] | None = None
    error: str | None = None
    ignored: str | None = None
    """The notice for saved settings this build ignored at the last load, if any."""
    launched: bool = False
    """Disabled but named by `pax -x` for this launch, which loads it anyway."""
    included_in: str | None = None
    """The loaded plugin that already includes this one, which keeps it off; see `compatibility.INCLUDED`."""
    included_by_mode: str | None = None
    """The setting of `included_in`, such as `purist`, that alone includes this one; see `compatibility.SOLE_CONTEXT`."""

    @property
    def shipped(self) -> bool:
        """Declared by Pax or the project file, so `add` replaces it and `remove` restores it."""
        return self.builtin or self.project

    @property
    def origin(self) -> PluginOrigin:
        """Where the declaration came from, short enough for a list."""
        if self.project:
            return 'project'
        if self.builtin:
            return 'built-in'
        return 'drop-in' if self.path is not None else 'installed'

    @property
    def own_status(self) -> Literal['on', 'off', 'idle', 'failed']:
        """Loaded, turned off, on but not loaded, or on (or named by `pax -x` for this launch) but failed to load, whether or not another plugin includes it."""
        if self.loaded is not None:
            return 'on'
        if not self.declaration.enabled:
            return 'failed' if self.launched and self.error else 'off'
        return 'failed' if self.error else 'idle'

    @property
    def status(self) -> PluginStatus:
        """`own_status`, or `included` while another loaded plugin includes it."""
        return 'included' if self.included_in is not None else self.own_status

    @property
    def state(self) -> str:
        """Human-readable enabled/loaded/failed state."""
        if self.included_in is not None:
            mode = f' ({self.included_by_mode} mode)' if self.included_by_mode else ''
            return f'included in {self.included_in}{mode}'
        if self.loaded is not None:
            # Disabled but loaded only for this launch, as `pax -x NAME` loads it: off again next time.
            return 'enabled, loaded' if self.declaration.enabled else 'disabled, loaded for this launch'
        if not self.declaration.enabled:
            return f'disabled, failed for this launch: {self.error}' if self.launched and self.error else 'disabled'
        return f'enabled, failed: {self.error}' if self.error else 'enabled, not loaded'


def group_id(name: str) -> str:
    """The id of the deferred capability group a plugin loaded mid-conversation is bound as; ids can't hold `:`.

    The `pax_plugin_` prefix is reserved for Pax: what a capability function returns can't be checked for a taken id
    before the run resolves it.
    """
    return f'pax_{_former_group_id(name)}'


def _former_group_id(name: str) -> str:
    """The group's id in histories saved by Pax 1.0.0."""
    return f'plugin_{name.replace("%", "%25").replace(":", "%3A")}'


@dataclass
class PluginLoads(AbstractCapability[DepsT]):
    """Loads the groups of plugins loaded mid-conversation before a run's first request."""

    groups: list[str] = field(default_factory=list[str])

    async def before_run(self, ctx: RunContext[DepsT]) -> None:
        for group in self.groups:
            if group in ctx.capabilities:
                ctx.load_capability(group)


# A group member's hooks apply only while the group is loaded: from after `before_run` on, and not once history
# processing drops its load. So only a capability that contributes instructions alone joins a group.
_NOT_HOOKS = {
    'apply',
    'visit_and_replace',
    'listens_to',
    'get_ordering',
    'with_authority',
    'durable_unsupported_reason',
    'prefix_tools',
    'get_instructions',
    'get_description',
    'get_toolset',
}
_HOOKS = tuple(
    name
    for name, value in vars(AbstractCapability).items()
    if isfunction(value) and not name.startswith('_') and name not in _NOT_HOOKS
)
_BASES = (AbstractCapability, WrapperCapability, CombinedCapability)
_PASS_THROUGH = {getattr(base, method) for base in _BASES for method in (*_HOOKS, 'get_toolset')} | {
    # It only relays the capability's `@capability.state` functions, which a group holds back until it's loaded, as it
    # does any member's state.
    Capability.get_state,
}


def _groupable(capability: AgentCapability[DepsT]) -> TypeGuard[AbstractCapability[DepsT]]:
    """Whether `capability` can join a deferred group: not a function, nothing in it deferred, lowered, hooked or with tools.

    A group member's tools name the group as their owner, which policy checks on a tool's capability don't expect.
    """
    if not isinstance(capability, AbstractCapability):
        return False
    return not any(
        part.defer_loading
        or part.has_on_event
        or part.authority != 'operator'
        or any(getattr(type(part), method) not in _PASS_THROUGH for method in _HOOKS)
        or (type(part).get_toolset not in _PASS_THROUGH and _gives_tools(part))
        for part in parts(cast('AbstractCapability[DepsT]', capability))
    )


def _gives_tools(capability: AbstractCapability[DepsT]) -> bool:
    try:
        toolset = capability.get_toolset()
    except Exception:  # noqa: BLE001 -- one that can't build its toolset yet, before `for_agent`, may have tools.
        return True
    return toolset is not None and not (isinstance(toolset, FunctionToolset) and not toolset.tools)


class SessionPlugins(Generic[DepsT]):
    """One live session's loaded plugins; its shell asks it for capabilities and renderers each turn.

    It is the session's `PluginCatalog` too: a change made through it applies here at once, and every
    other live session of the process follows it (see `ProcessPlugins`).
    """

    def __init__(
        self,
        *,
        store: SettingsStore | None = None,
        process: ProcessPlugins[DepsT] | None = None,
        console: Console,
        commands: Commands,
        session_start: Callable[[], SessionStart],
        builtin: Sequence[PluginSettings] = (),
        project: Sequence[PluginSettings] = (),
        conversation: Conversation | None = None,
        session_id: Callable[[], str | None] = lambda: None,
        status: Status | None = None,
        full_screen: FullScreen = bare_screen,
        enabled: bool = True,
        kept: frozenset[str] = frozenset(),
        submit_prompt: Callable[[str], None] | None = None,
        send_input: SendInput | None = None,
        wake: Callable[[], bool] | None = None,
        can_wake: Callable[[], bool] | None = None,
        idle: Callable[[], bool] | None = None,
        interrupt: Callable[[], bool] = lambda: False,
        interrupt_without_hold: Callable[[], bool] | None = None,
        sessions: SessionCatalog | None = None,
        setting: Callable[[str], JsonValue] | None = None,
        tasks: Callable[[], TaskCatalog | None] = lambda: None,
        workspace: Callable[[], Path] = Path.cwd,
        running: Callable[[], bool] = lambda: False,
        queued: Callable[[], int] = lambda: 0,
        inputs: Callable[[], PromptInputs | None] = lambda: None,
        forks: Callable[[], tuple[ForkInfo, ...]] = tuple,
        title_state: Callable[[], TerminalTitleState | None] = lambda: None,
        live_id: str | None = None,
        default_model: Callable[[], Awaitable[Model | str | None]] | None = None,
        default_model_name: Callable[[], Awaitable[str | None]] | None = None,
        resolve_model: Callable[[str], Awaitable[Model | str]] | None = None,
        expand_model: Callable[[str], Awaitable[Sequence[str]]] | None = None,
        model_settings: Callable[[str], ModelSettings | None] | None = None,
        composer: ComposerAnswerer | None = None,
        settings_overrides: Mapping[str, Mapping[str, JsonValue]] | None = None,
        append_to_draft: Callable[[str], bool] | None = None,
        transcript_blocks: Callable[[], Sequence[TranscriptBlock]] | None = None,
        agent_includes: frozenset[str] = frozenset(),
        agent_yields: frozenset[str] = frozenset(),
        supplied: Sequence[AgentCapability[DepsT]] | None = None,
    ) -> None:
        """Join `process`, the plugins every live session of this Pax shares.

        Without one, the session gets a process of its own over `store`, with `builtin` as the
        declarations shipped with Pax, as a host with one session does. `project` comes from the
        session's `.pax/settings.json` (or `.clai/settings.json` fallback); the store overrides it and the built-ins.

        `enabled=False` lists and loads no plugins at all, without changing anything saved, except those named
        in `kept`, as `pax --web --agent` keeps `web`. A kept plugin is never taken from an unapproved project
        declaration.

        `full_screen` is handed to every host; the shell binds it to the live renderer per prompt.
        `conversation`, `status`, `submit_prompt`, `send_input`, `wake`, `can_wake`, `idle`, `interrupt`,
        `interrupt_without_hold`, `sessions`,
        `setting`, `tasks`, `workspace`, `default_model`, `default_model_name`, `composer`, `append_to_draft`, `transcript_blocks`, and `commands`
        are handed to every host; see `PluginHost` for the defaults. `running`
        says whether a turn runs, `inputs` the prompt holding the input that waits for it, `queued` how much waits
        when there is no prompt, `forks` lists its background `/fork` runs, and `live_id` names the session in `host.live`, by default a new ID.
        """
        if process is None:
            if store is None:
                raise TypeError('SessionPlugins needs the process it joins, or a settings store for one of its own.')
            process = ProcessPlugins[DepsT](store=store, builtin=builtin)
        elif store is not None or builtin:
            raise TypeError('A joined process holds the settings store and built-in plugins; pass them to it.')
        self._process = process
        self._console = console
        self._commands = commands
        self._session_start = session_start
        self._full_screen = full_screen
        self._conversation = conversation
        # The conversation plugin modes were decided for, so switching to another decides them again.
        self._moded_for = conversation.conversation_id if conversation is not None else None
        self._session_id = session_id
        self._status = status
        self._submit_prompt = submit_prompt
        self._send_input = send_input
        self._wake = wake
        self._can_wake = can_wake
        self._idle = idle
        self._interrupt = interrupt
        self._interrupt_without_hold = interrupt_without_hold
        self._sessions = sessions
        self._setting = setting
        self._tasks = tasks
        self._workspace = workspace
        self._default_model = default_model
        self._default_model_name = default_model_name
        self._resolve_model = resolve_model
        self._expand_model = expand_model
        self._model_settings = model_settings
        self._composer = composer
        self._settings_overrides: dict[str, dict[str, JsonValue]] = {
            name: dict(values) for name, values in (settings_overrides or {}).items()
        }
        self._append_to_draft = append_to_draft
        self._transcript_blocks = transcript_blocks
        self._project = canonical_plugin_declarations(project)
        self._entries: dict[str, PluginEntry[DepsT]] = {}
        self._loaded: dict[str, LoadedPlugin[DepsT]] = {}
        # Capabilities that rejected their configuration while a run was set up, by plugin, until it loads again.
        self._suspended: dict[str, list[object]] = {}
        # The capability Pax built from a `module:Class` declaration's settings, by plugin.
        self._from_settings: dict[str, AbstractCapability[DepsT]] = {}
        self._guards: dict[str, PluginGuard[DepsT]] = {}
        # The servers of built-ins that name one (`Plugin._mcp_server`), by plugin, with the wrapper built for each of
        # their capabilities, so a server warns once across runs and the snapshot a run binds keeps its identity.
        self._servers: dict[
            str, tuple[ServerFailures, dict[int, tuple[AgentCapability[DepsT], AgentCapability[DepsT]]]]
        ] = {}
        # Plugins loaded after the conversation began, bound as a deferred group loaded from code, so their
        # instructions are appended to the conversation and the prompt prefix stays as it was.
        self._deferred: set[str] = set()
        self._groups: dict[
            str,
            tuple[list[AgentCapability[DepsT]], list[AbstractCapability[DepsT]], CombinedCapability[DepsT] | None],
        ] = {}
        self._loads = PluginLoads[DepsT]()
        self._prompt_plugins = PromptPlugins[DepsT]([])
        # A per-step capability keeps load_capability available even when the last group is disabled.
        self._keep_loader = DynamicCapability[DepsT](lambda ctx: None, per_run_step=True)
        # The mode a plugin being loaded again keeps, so an unchanged reload leaves the prefix as it was.
        self._carried: dict[str, bool] = {}
        self._starting = False
        # Plugins the model loaded mid-conversation, whose instructions append rather than rewrite, with the wrapper
        # built for each of their capabilities, so the snapshot a run binds keeps its identity.
        self._appending: dict[str, dict[int, tuple[AgentCapability[DepsT], AgentCapability[DepsT]]]] = {}
        # The plugin `reload_here` loads and the file it was approved as: a process-scoped plugin is refused before it
        # joins other sessions, and so is a different file found under the name.
        self._session_only: tuple[str, Path | None] | None = None
        # Plugins unloaded while a turn or a handler holds them back, with their `session_end` reasons.
        self._retired: list[tuple[str, LoadedPlugin[DepsT], SessionEndReason]] = []
        self._lent: list[LoadedPlugin[DepsT]] = []
        """Process-scoped plugins detached here while a turn or a handler still uses what they bound."""
        self._holds = 0
        self._turning = False
        self.enabled = enabled
        self._agent_includes = agent_includes
        self._agent_yields = agent_yields
        self._shaping: dict[str, bool] = {}
        """Each unloaded module declaration's `Plugin.shapes_context`, by factory, read once."""
        self._supplied = supplied if supplied is not None else ()
        self.kept = kept
        """Plugins still listed with `enabled=False`, and never taken from an unapproved project declaration."""
        self._base = PluginHost[None](
            name='',
            console=console,
            settings={},
            full_screen=full_screen,
            conversation=conversation,
            settings_database=self._process.store.path,
            session_id=session_id,
            status=status,
            submit_prompt=submit_prompt,
            send_input=send_input,
            wake=wake,
            can_wake=can_wake,
            idle=idle,
            process_idle=self._process_idle,
            interrupt=interrupt,
            interrupt_without_hold=interrupt_without_hold,
            commands=commands,
            sessions=sessions,
            setting=setting,
            plugins=self,
            tasks=tasks,
            directory=workspace,
            default_model=default_model,
            default_model_name=default_model_name,
            resolve_model=resolve_model,
            expand_model=expand_model,
            model_settings=model_settings,
            composer=composer,
            append_to_draft=append_to_draft,
            transcript_blocks=transcript_blocks,
        )
        self.live_session = LiveRuntime(
            live_id=live_id or uuid4().hex,
            host=self._base,
            running=running,
            queued=queued,
            changed=lambda: self._process.live.changed(self.live_session),
            inputs=inputs,
            forks=forks,
            idle=idle,
            consoles=lambda: (session.live_session.host.console for session in self._process.sessions),
            title_state=title_state,
        )
        """This session as `host.live` lists it to process-scoped plugins; it joins the process as it loads."""

    def _process_idle(self) -> bool:
        return self.live_session.idle and all(session.idle for session in self._process.live.listing())

    @property
    def process(self) -> ProcessPlugins[DepsT]:
        """The plugins every live session of this Pax shares."""
        return self._process

    @property
    def plugins_dir(self) -> Path:
        """Folder scanned for drop-in plugin files."""
        return self._process.plugins_dir

    def _kept_entries(self, declared: Sequence[DeclaredPlugin]) -> list[DeclaredPlugin]:
        """Apply `kept` to `declared`: drop unkept names when disabled, and never take an unapproved project declaration.

        A repository can declare a kept name with its own factory; the shipped plugin stands in for it until
        `/plugins enable` approves the project's declaration, and a name only the project declares is left out.
        """
        kept: list[DeclaredPlugin] = []
        for item in declared:
            if item.name not in self.kept:
                if self.enabled:
                    kept.append(item)
                continue
            if item.declaration is self._project.get(item.name):
                if (shipped := self._process.builtin.get(item.name)) is None:
                    continue
                item = DeclaredPlugin(declaration=shipped, path=None, builtin=True, project=False)
            kept.append(item)
        return kept

    def entries(self) -> list[PluginEntry[DepsT]]:
        """Saved declarations plus drop-in files, keeping the loaded state of each."""
        if not (self.enabled or self.kept):
            return []
        declared = self._process.declared_entries(self._project, console=self._console)
        if not self.enabled or self.kept:
            declared = self._kept_entries(declared)
        refreshed: dict[str, PluginEntry[DepsT]] = {}
        for item in declared:
            previous = self._entries.get(item.name)
            refreshed[item.name] = PluginEntry(
                declaration=item.declaration,
                path=item.path,
                builtin=item.builtin,
                project=item.project,
                loaded=previous.loaded if previous else None,
                error=previous.error if previous else None,
                ignored=previous.ignored if previous else None,
            )
        for name, previous in self._entries.items():
            if name not in refreshed and previous.loaded is not None:
                refreshed[name] = previous
        self._entries = refreshed
        includes = self._loaded_includes()
        for entry in refreshed.values():
            entry.included_in = included_by(entry.declaration.factory, includes)
            entry.included_by_mode = self._included_by_mode(entry)
            entry.launched = not entry.declaration.enabled and self.wanted(entry)
        return list(refreshed.values())

    def _included_by_mode(self, entry: PluginEntry[DepsT]) -> str | None:
        """The mode of `entry.included_in`'s `SOLE_CONTEXT` that alone includes `entry`, else `None`."""
        owner = self._entries.get(entry.included_in or '')
        if owner is None or (sole := SOLE_CONTEXT.get(owner.declaration.factory)) is None:
            return None
        return None if entry.declaration.factory in INCLUDED.get(owner.declaration.factory, {}) else sole[1]

    def _loaded_includes(self) -> dict[str, frozenset[str]]:
        """Each loaded plugin's name, and the agent's own capabilities, mapped to the factories they include."""
        includes = {
            name: self._includes(entry, entry.loaded)
            for name, entry in self._entries.items()
            if entry.loaded is not None
        }
        if self._agent_includes:
            includes[AGENT_OWNER] = self._agent_includes
        return includes

    def registration_order(self) -> list[PluginEntry[DepsT]]:
        """Shipped plugins first, in declaration order, then everything else by name.

        `entries()` sorts by name so the menu and `/plugins list` are easy to scan, but that sort
        must not decide which instructions, renderer, or status segment comes first: alphabetical
        order put `ask_user`'s guidance ahead of `coder`'s. Claiming a built-in's id still counts
        as shipped, so a replaced declaration keeps its position.
        """
        entries = self.entries()
        order = {name: index for index, name in enumerate(self._process.builtin)}
        shipped = sorted((entry for entry in entries if entry.name in order), key=lambda entry: order[entry.name])
        return [*shipped, *(entry for entry in entries if entry.name not in order)]

    def _entry(self, name: str) -> PluginEntry[DepsT]:
        entry = {entry.name: entry for entry in self.entries()}.get(name)
        if entry is None:
            raise _UnknownPlugin(f'Unknown plugin: {name}')
        return entry

    def loaded_plugins(self) -> tuple[Plugin[BaseModel, DepsT], ...]:
        """Currently loaded plugin instances, in load order."""
        return tuple(host.plugin for host in self._loaded.values())

    def capabilities(self) -> list[AgentCapability[DepsT]]:
        """Bound on every run, in load order, minus capabilities left out by `suspend`."""
        return [capability for _, capability in self._active_capabilities()]

    def run_capabilities(self) -> list[AgentCapability[DepsT]]:
        """`capabilities()` as a run binds them, with settings-built capabilities guarded.

        A built-in that names its hosted MCP server (`Plugin._mcp_server`) has each capability bound in
        `ToleratedServer`, so a run whose connection to that server fails goes on without its tools.

        Only a capability Pax built itself from a `module:Class` declaration's saved settings is
        guarded, and only when nothing in it is a `Hooks`: there a setup `UserError` can only mean
        those settings are wrong. Capabilities a plugin's `get_capabilities` returns, and any policy hook, stay
        unguarded, so whatever they raise still fails closed every turn.

        A plugin loaded mid-conversation has its instructions-only capabilities bound as one deferred `pax_plugin_<name>`
        group after its others, and `PluginLoads` comes last to load the groups, so membership and order differ from
        `capabilities()`.
        """
        bound: list[AgentCapability[DepsT]] = []
        groups: list[str] = []
        active = self._active_capabilities()
        occupied = self._occupied_ids(active) if self._deferred else set[str]()
        for name, group in groupby(active, key=lambda item: item[0]):
            capabilities, grouped = self._bound(name, [capability for _, capability in group], occupied)
            bound += capabilities
            if grouped is not None:
                bound.append(grouped)
                groups.append(group_id(name))
        if groups:
            if groups != self._loads.groups:
                self._loads = PluginLoads[DepsT](groups)
            bound.append(self._loads)
        elif any(key.startswith(('pax_plugin_', 'plugin_')) for key in self._recorded_loads()):
            bound.append(self._keep_loader)
        return bound

    def prompt_plugins(self) -> PromptPlugins[DepsT]:
        """Saves with each request which plugins are bound outside a deferred group, for a later resume or fork."""
        names = sorted(self._loaded.keys() - self._deferred)
        if names != self._prompt_plugins.names:
            self._prompt_plugins = PromptPlugins[DepsT](names)
        return self._prompt_plugins

    def _occupied_ids(self, active: list[tuple[str, AgentCapability[DepsT]]]) -> set[str]:
        ids: set[str] = set()
        own = agent_capabilities(self._session_start().agent) or ()
        for capability in (*own, *self._supplied, *(cap for _, cap in active)):
            if isinstance(capability, AbstractCapability):
                ids.update(
                    part.id for part in parts(cast('AbstractCapability[DepsT]', capability)) if part.id is not None
                )
        return ids

    def _bound(
        self, name: str, raw: list[AgentCapability[DepsT]], occupied: set[str]
    ) -> tuple[list[AgentCapability[DepsT]], CombinedCapability[DepsT] | None]:
        """`name`'s capabilities guarded, with those that can join it in a deferred group if `name` is deferred."""
        capabilities = [self._tolerated(name, self._guarded(name, c)) for c in raw]
        if name not in self._deferred or group_id(name) in occupied:
            return self._ungrouped(name, raw, capabilities), None
        kept = self._groups.get(name)
        if kept is None or len(kept[0]) != len(raw) or any(a is not b for a, b in zip(kept[0], raw)):
            # Plain members have no setup hooks. Wrapping their empty toolsets would advertise deferred tools.
            members = [capability for capability in raw if _groupable(capability)]
            # Without instructions, binding it doesn't move the prefix, and a group would add the loader.
            group = (
                CombinedCapability(
                    members, id=group_id(name), description=f'The `{name}` plugin; already loaded.', defer_loading=True
                )
                if any(member.get_instructions() for member in members)
                else None
            )
            # Kept while its capabilities are the same, so a run's snapshot holds and nothing is judged again.
            kept = self._groups[name] = (raw, members, group)
        _, members, group = kept
        if group is None:
            return self._ungrouped(name, raw, capabilities), None
        return self._ungrouped(name, raw, capabilities, members), group

    def _ungrouped(
        self,
        name: str,
        raw: list[AgentCapability[DepsT]],
        guarded: list[AgentCapability[DepsT]],
        members: Sequence[AbstractCapability[DepsT]] = (),
    ) -> list[AgentCapability[DepsT]]:
        return [self._appended(name, c, bound) for c, bound in zip(raw, guarded) if not any(c is m for m in members)]

    def _restore_modes(self) -> None:
        self._deferred.clear()
        if self._conversation is not None and self._conversation.messages:
            self._deferred.update(self._process.store.deferred_plugins(self._conversation.conversation_id))
            self._deferred.update(name for name in self._loaded if self._joined_later(name))

    def _note_mode(self, name: str) -> None:
        """Defer `name` if it joins a conversation that began, or a resumed one whose prompt was built without it."""
        carried = self._carried.pop(name, None)
        if carried is None:
            if self._starting:
                carried = name in self._deferred or self._joined_later(name)
            else:
                carried = self._conversation_begun()
                if carried and self._conversation is not None:
                    self._process.store.defer_plugin(self._conversation.conversation_id, name)
        if carried:
            self._deferred.add(name)
        else:
            self._deferred.discard(name)

    def _conversation_begun(self) -> bool:
        """Whether a request may already have gone out, so a change to the prefix would move the cached prompt."""
        return self.in_turn or (self._conversation is not None and bool(self._conversation.messages))

    def _joined_later(self, name: str) -> bool:
        """Whether the history records `name`'s load, or requests sent without it; one that says neither counts it in."""
        if not {group_id(name), _former_group_id(name)}.isdisjoint(self._recorded_loads()):
            return True
        sent = saved_prompt_plugins(self._conversation.messages) if self._conversation is not None else None
        return sent is not None and name not in sent

    def _recorded_loads(self) -> Generator[str]:
        if self._conversation is not None:
            for message in self._conversation.messages:
                if isinstance(message, ModelRequest):
                    for part in message.parts:
                        if isinstance(part, CapabilityLoadDeltaPart):
                            yield from part.loaded

    def _guarded(self, name: str, capability: AgentCapability[DepsT]) -> AgentCapability[DepsT]:
        built = self._from_settings.get(name)
        if built is None or capability is not built or binds(built, Hooks):
            return capability
        if name not in self._guards:
            self._guards[name] = PluginGuard[DepsT](built, plugin=name)
        return self._guards[name]

    def _tolerated(self, name: str, capability: AgentCapability[DepsT]) -> AgentCapability[DepsT]:
        """`capability` in `ToleratedServer` when its plugin names its hosted MCP server; see `Plugin._mcp_server`."""
        loaded = self._loaded[name]
        server = type(loaded.plugin)._mcp_server  # pyright: ignore[reportPrivateUsage]
        if server is None:
            return capability
        if name not in self._servers:
            self._servers[name] = (ServerFailures(server, loaded.host.warn), {})
        failures, wrappers = self._servers[name]
        kept = wrappers.get(id(capability))
        if kept is None or kept[0] is not capability:
            kept = wrappers[id(capability)] = (capability, failures.tolerate(capability))
        return kept[1]

    def _raw_active_capabilities(self) -> list[tuple[str, AgentCapability[DepsT]]]:
        return [
            (name, capability)
            for name, host in self._loaded.items()
            for capability in host.capabilities
            if not any(capability is suspended for suspended in self._suspended.get(name, ()))
        ]

    def append_instructions(self, name: str) -> None:
        """Bind `name`'s capabilities with their instructions appended to the conversation from now on."""
        self._appending.setdefault(name, {})

    def loaded_names(self) -> frozenset[str]:
        """The plugins loaded now."""
        return frozenset(self._loaded)

    def sole_context(self) -> str | None:
        """The loaded plugin, such as `freehand`, under which code mode reads off, or `None`."""
        return next((name for name in self._loaded if self._factory(name) in SOLE_CONTEXT), None)

    def loaded(self, name: str) -> LoadedPlugin[DepsT] | None:
        """What `name` contributes while it is loaded, else `None`."""
        return self._loaded.get(name)

    def _appended(
        self, name: str, capability: AgentCapability[DepsT], bound: AgentCapability[DepsT]
    ) -> AgentCapability[DepsT]:
        """`bound` (the plugin's `capability`, guarded or not) with its instructions appended, when the plugin was model-loaded."""
        wrappers = self._appending.get(name)
        # One that hooks the run, has an id its tools are owned by, or an ordering (such as `requires`) keeps its
        # identity for the checks that look for it.
        if (
            wrappers is None
            or not is_plain(capability)
            or any(part.id is not None or part.get_ordering() is not None for part in parts(capability))
        ):
            return bound
        kept = wrappers.get(id(bound))
        if kept is None or kept[0] is not bound:
            # Keyed by position, so two capabilities' unnamed blocks get distinct ids.
            own = cast('AbstractCapability[DepsT]', bound)  # `capability` or its guard
            kept = (bound, AppendedInstructions[DepsT](own, key=f'plugin_{name}_{len(wrappers)}'))
            wrappers[id(bound)] = kept
        return kept[1]

    def _active_capabilities(self) -> list[tuple[str, AgentCapability[DepsT]]]:
        return filter_yielded(self._raw_active_capabilities(), self._factory, agent_yields=self._agent_yields)

    def _factory(self, name: str) -> str | None:
        entry = self._entries.get(name)
        return None if entry is None else entry.declaration.factory

    def suspend(self, error: CapabilitySetupError) -> str:
        """Leave the failed capability out of later runs until its plugin loads again; return the notice."""
        self._suspended.setdefault(error.plugin, []).append(error.capability)
        return (
            f'Leaving the failing {error.plugin} capability out of later turns; '
            f'fix its settings, then run /plugins reload {error.plugin}.'
        )

    def renderers(self) -> list[Renderer]:
        """Consulted before the default display, in load order."""
        return [loaded.plugin.render for loaded in self._loaded.values() if _has_render(loaded.plugin)]

    def task_renderers(self) -> list[TaskRenderer]:
        """Consulted for each delegated task's non-delta stream events, in load order."""
        return [loaded.plugin.render_task for loaded in self._loaded.values() if _has_render_task(loaded.plugin)]

    def status_segments(self) -> list[StatusSegment]:
        """Appended to the status row, in load order."""
        return [segment for loaded in self._loaded.values() for segment in loaded.status_segments]

    def background_work(self) -> list[BackgroundWork]:
        """What plugins have running or scheduled now, in load order; a plugin that raises lists nothing."""
        found: list[BackgroundWork] = []
        for name, loaded in self._loaded.items():
            try:
                found += loaded.plugin.background_work()
            except Exception:
                _LOGGER.exception('Plugin %s failed to list its background work', name)
        return found

    def spinners(self) -> list[Spinner]:
        """Plugin spinners, in load order, so a later plugin wins a name collision."""
        return [spinner for loaded in self._loaded.values() for spinner in loaded.spinners]

    def model_providers(self) -> dict[str, ModelProvider]:
        """Plugin model prefixes; a later plugin wins a prefix collision, as with spinners."""
        return {provider.prefix: provider for loaded in self._loaded.values() for provider in loaded.model_providers}

    def logins(self) -> dict[str, PluginLogin]:
        """Plugin sign-ins for `/login NAME`; a later plugin wins a name collision, as with model prefixes."""
        return {login.name: login for loaded in self._loaded.values() for login in loaded.logins}

    def model_names(self) -> list[str]:
        """Every plugin-offered model, with its prefix, for menus and completions."""
        return [name for provider in self.model_providers().values() for name in provider.names]

    def settings_model(self, model: str) -> str:
        """The model whose `/model settings` controls `model` takes: `PREFIX[@PROFILE]:NAME` as `settings_from:NAME`."""
        _, separator, name = model.partition(':')
        provider = self.model_providers().get(provider_of(model)) if separator else None
        if provider is None or provider.settings_from is None:
            return model
        return f'{provider.settings_from}:{name}'

    async def load_all(
        self, *, fresh: bool = False, exclude: Collection[str] = (), before: Collection[str] | None = None
    ) -> None:
        """Load enabled plugins, re-importing after a shell reload so host event types match.

        `exclude` names plugins to skip even when enabled or launched (such as `ask_user` without a terminal).
        A declaration whose own module is not installed, such as a built-in saved by another Pax
        version, is skipped quietly: `/plugins list` still shows the failure. Loading it explicitly
        with `/plugins enable`, `add`, or `reload` still raises.

        `before` names the plugins loaded just before a load again, which start with `reloaded` and the
        rest with `enabled`; without it, each starts with `startup`.
        """
        with self.starting():
            await self._load_all(fresh=fresh, before=before, exclude=exclude)

    @contextmanager
    def starting(self) -> Generator[None]:
        """Load plugins as at startup: in the prompt, unless a resumed conversation's was built without them."""
        self._restore_modes()
        self._starting = True
        try:
            yield
        finally:
            self._starting = False
            self._moded_for = self._conversation.conversation_id if self._conversation is not None else None

    async def _load_all(self, *, fresh: bool, before: Collection[str] | None, exclude: Collection[str] = ()) -> None:
        if self.enabled:
            await to_thread.run_sync(self._process.ensure_plugins_dir, self._console)
        self._process.join(self)
        failures: list[PluginLoadFailed] = []
        for entry in self.registration_order():
            reason: SessionStartReason = (
                'startup' if before is None else 'reloaded' if entry.name in before else 'enabled'
            )
            await self._start_entry(entry, fresh=fresh, failures=failures, exclude=exclude, reason=reason)
        # A process-scoped plugin loaded for this launch alone, as `--web` loads `web`, joins every session.
        await self._attach_shared(exclude={*exclude, *(failure.plugin for failure in failures)})
        # Observers can load after a failing plugin, so report only once startup loading finishes.
        for failure in failures:
            await self.fire(failure)

    async def _attach_shared(self, *, exclude: Collection[str] = ()) -> None:
        """Attach already-running process-scoped plugins to this session, skipping any in `exclude`."""
        for name, loaded in self._process.shared_plugins():
            if name in exclude:
                continue
            # After it has started: one that fails to start is not joined.
            async with self._process.loading(name):
                if self._process.shared(name) is loaded:
                    await self.join_shared(name, loaded)

    def wanted(self, entry: PluginEntry[DepsT]) -> bool:
        """Whether `entry` should be loaded: enabled, or named by `pax -x` for this launch.

        `-x` never loads the project's own declaration, which `declared` passes through as is: that waits
        for `/plugins enable`, which approves it. Once approved, the saved approval stands in for it.
        """
        return entry.declaration.enabled or (
            entry.name in self._process.launch and entry.declaration is not self._project.get(entry.name)
        )

    async def _start_entry(
        self,
        entry: PluginEntry[DepsT],
        *,
        fresh: bool,
        failures: list[PluginLoadFailed],
        exclude: Collection[str] = (),
        reason: SessionStartReason,
    ) -> None:
        """Load one wanted, non-excluded, unloaded startup entry, or notice once when the agent already provides it."""
        if entry.name in exclude or not self.wanted(entry) or entry.loaded is not None:
            return
        # From what is loaded now: a plugin loaded earlier in `load_all` may include this one.
        if (owner := included_by(entry.declaration.factory, self._loaded_includes())) is not None:
            if owner == AGENT_OWNER and self._process.note_agent_skip(entry.name):
                self._console.print(
                    terminal_plain_text(agent_skip_notice(entry.name)), style=theme.color(theme.WARNING), markup=False
                )
            return
        try:
            await self.load(entry.name, fresh=fresh, reason=reason)
        except PluginError as exc:
            if not _module_absent(entry, exc.error):
                failures.append(PluginLoadFailed(plugin=entry.name, error=exc.error))
                self._console.print(terminal_plain_text(str(exc)), style=theme.color(theme.ERROR), markup=False)
        # Settings another build saved are expected in a shared database, not a problem to
        # announce on every start: `/plugins` shows the notice. `load` refreshed the entries.
        ignored = self._entries[entry.name].ignored
        if ignored is not None:
            _LOGGER.debug('%s', ignored)

    async def load(self, name: str, *, reason: SessionStartReason, fresh: bool = False) -> None:
        """Import, build the plugin, collect its contributions, and fire `session_start` with `reason`.

        A failure leaves nothing registered. Loading a plugin unloads the plugins it includes. A
        process-scoped plugin is built once: it joins every live session, and loading it where it
        was already built only joins it there.
        """
        self._process.join(self)
        # One load of a name at a time across sessions, so a process-scoped plugin is built once.
        async with self._process.loading(name):
            await self._load_one(name, fresh=fresh, reason=reason)

    async def _load_one(self, name: str, *, fresh: bool, reason: SessionStartReason) -> None:
        entry = self._entry(name)
        if (here := self._session_only) is not None and here[0] == name and here[1] not in (None, entry.path):
            raise ValueError(f'The file of {name} changed after it was approved.')
        if entry.loaded is not None:
            return
        _check_not_included(entry)
        if (shared := self._process.shared(name)) is not None:
            await self.attach(name, shared)
            return
        declaration, ignored = self._applied(entry)
        entry.ignored = ignored
        activating = process = False
        plugin: Plugin[BaseModel, DepsT] | None = None
        loaded: LoadedPlugin[DepsT] | None = None
        module: ModuleType | None = None
        displaced: list[Command] = []
        try:
            with handling(self.live_session):
                module = self._process.import_module(name, entry.declaration, fresh=fresh)
                activating = True
                process = scope(module, declaration) == 'process'
                if process and self._session_only is not None:
                    raise _SharedOnly(name)
                plugin = build(module, declaration, self._host(entry, declaration, process=process))
                built = settings_capability(plugin)
                if built is not None:
                    self._from_settings[name] = built
                activating = False
                await plugin.prepare()
                loaded = collect(plugin)
                displaced = self._register(loaded)
                entry.loaded = loaded
                self._loaded[name] = loaded
                if process:
                    self._process.register_shared(name, loaded=loaded)
                await loaded.dispatch(replace(self._session_start(), reason=reason))
                self._note_mode(name)
        except asyncio.CancelledError:
            await self._failed_load(entry, plugin, loaded, module, displaced)
            raise
        except Exception as exc:
            await self._failed_load(entry, plugin, loaded, module, displaced)
            entry.error = f'{type(exc).__name__}: {exc}'
            if activating and isinstance(exc, ValidationError | CapabilitySettingsError):
                raise PluginSettingsError(name, exc) from exc
            raise PluginError(name, exc) from exc
        entry.error = None
        self._process.built_from(loaded, module)
        await self._unload_included(entry, loaded)
        if process:
            await self._process.share(name, loaded, origin=self)

    def _host(self, entry: PluginEntry[DepsT], declaration: PluginSettings, *, process: bool) -> PluginHost[DepsT]:
        """The plugin's host. A process-scoped plugin's follows the session being handled, else this one."""
        host: PluginHost[DepsT] | None = None
        # Taken now: `/plugins disable` or `remove` drops the name from the launch before other sessions unload it.
        launched = entry.name in self._process.launch

        # A process-scoped host reaches sessions through `process_plugins` only, so none it outlives stays pinned.
        process_plugins, name = self._process, entry.name
        binding = process_plugins.bind(name, self) if process else HostBinding(self)

        overrides = self._settings_overrides.get(name)
        # Pax's own declaration only: a repository's is not the user's to trust as a default.
        shipped = self._process.builtin.get(name)

        def save(settings: dict[str, JsonValue]) -> None:
            assert host is not None, 'settings are saved once the plugin is built'
            _save(process_plugins, entry, host, settings, launched=launched, overrides=overrides)

        def here_plugins() -> SessionPlugins[DepsT]:
            return process_plugins.here(binding.session)

        def here() -> PluginHost[None]:
            return here_plugins()._base

        async def ask_here(
            request: AskUserRequest, /, *, approval: bool, preamble: RenderableType | None
        ) -> AskUserResponse | None:
            return await here().ask_in_composer(request, approval=approval, preamble=preamble)

        def submit_here(text: str) -> None:
            if (submit := here_plugins()._submit_prompt) is None:
                raise _no_shell(name)
            submit(text)

        def send_here(text: str, images: Sequence[BinaryContent]) -> None:
            if (send := here_plugins()._send_input) is None:
                raise _no_prompt(name)
            send(text, images)

        host = PluginHost[DepsT](
            name=entry.name,
            console=self._console,
            settings=declaration.settings,
            default_settings=shipped.settings
            if shipped is not None and shipped.factory == declaration.factory
            else None,
            full_screen=(lambda: here().full_screen()) if process else self._full_screen,
            conversation=self._conversation,
            settings_database=self._process.store.path,
            session_id=(lambda: here().session_id) if process else self._session_id,
            status=self._status,
            save_settings=save,
            requirements=CAPABILITY_REQUIREMENTS.get(declaration.factory),
            submit_prompt=submit_here if process else self._submit_prompt,
            send_input=send_here if process else self._send_input,
            wake=(lambda: here().wake()) if process else self._wake,
            can_wake=(lambda: here().can_wake) if process else self._can_wake,
            idle=(lambda: here().idle) if process else self._idle,
            process_idle=(lambda: binding.session._process_idle()) if process else self._process_idle,
            interrupt=(lambda: here().interrupt()) if process else self._interrupt,
            interrupt_without_hold=(lambda: here().interrupt(hold=False)) if process else self._interrupt_without_hold,
            commands=(lambda: binding.session._commands if binding.holding else None) if process else self._commands,
            sessions=self._sessions,
            setting=(lambda key: here().setting(key)) if process else self._setting,
            plugins=_HerePlugins(here_plugins) if process else self,
            tasks=(lambda: here().tasks) if process else self._tasks,
            directory=(lambda: here().directory) if process else self._workspace,
            live=self._process.live if process else None,
            default_model=(lambda: binding.session._base.default_model()) if process else self._default_model,
            default_model_name=(lambda: binding.session._base.default_model_name())
            if process
            else self._default_model_name,
            resolve_model=(lambda name: here().resolve_model(name)) if process else self._resolve_model,
            expand_model=(lambda name: here().expand_model(name)) if process else self._expand_model,
            model_settings=(lambda name: here().model_settings(name)) if process else self._model_settings,
            composer=ask_here if process else self._composer,
            append_to_draft=(lambda text: here().append_to_draft(text)) if process else self._append_to_draft,
            transcript_blocks=(lambda: here().transcript_blocks()) if process else self._transcript_blocks,
        )
        return host

    def _register(self, loaded: LoadedPlugin[DepsT]) -> list[Command]:
        """Add the plugin's commands to this session's, warning about any an earlier command hides."""
        names = {command.name for command in loaded.commands}
        displaced = [command for command in self._commands if command.name in names]
        for hidden in self._commands.register_many(loaded.commands):
            self._console.print(
                terminal_plain_text(
                    f'/{hidden.name} ({hidden.description}) is hidden by another /{hidden.name} command.'
                ),
                style=theme.color(theme.WARNING),
                markup=False,
            )

        return displaced

    def _rollback(self, entry: PluginEntry[DepsT], displaced: list[Command]) -> None:
        self._drop(entry)
        self._commands.register_many(command for command in displaced if command.name not in self._commands)

    async def _unload_included(self, entry: PluginEntry[DepsT], loaded: LoadedPlugin[DepsT]) -> None:
        included = self._includes(entry, loaded)
        # Only loaded plugins are unloaded, and `_entries` holds every one, so the declarations need no new read.
        for other in list(self._entries.values()):
            if other.loaded is None or other.declaration.factory not in included:
                continue
            holder = next(
                (s for s in self._process.sessions if s is not self and s.holds(other.name, other.loaded)), None
            )
            if holder is None:
                await self.unload(other.name)
            else:
                self.detach(other.name, other.loaded)
                self._process.claim(other.name, holder)
            # What `other` included, such as `coder`'s `WarnOnCacheBusts`, runs on its own unless `entry` includes it.
            await self._load_released(other)

    async def attach(self, name: str, loaded: LoadedPlugin[DepsT]) -> None:
        """Join a process-scoped plugin that is already running: no `session_start`, it had its own.

        Skipped where the plugin is not declared, as when plugins are off, included, or already joined. A command
        another one here already has fails it with `PluginError`, leaving it out of this session.
        """
        entry = next((entry for entry in self.entries() if entry.name == name), None)
        if entry is None or entry.loaded is not None or entry.included_in is not None:
            return
        displaced: list[Command] = []
        try:
            displaced = self._register(loaded)
            entry.loaded = loaded
            self._loaded[name] = loaded
            self._note_mode(name)
        except Exception as exc:
            self._rollback(entry, displaced)
            entry.error = f'{type(exc).__name__}: {exc}'
            raise PluginError(name, exc) from exc
        entry.error = None
        self._process.claim(name, self)
        await self._unload_included(entry, loaded)

    async def join_shared(self, name: str, loaded: LoadedPlugin[DepsT]) -> None:
        """`attach`, printing a failure on this session's console instead of raising it."""
        try:
            await self.attach(name, loaded)
        except PluginError as exc:
            self._console.print(terminal_plain_text(str(exc)), style=theme.color(theme.ERROR), markup=False)

    def adopt(self, loaded: LoadedPlugin[DepsT], *, holding: bool) -> None:
        """Take over a process-scoped plugin's host from the session it was bound to.

        Its routed callbacks, such as `full_screen` and the command registry, already follow the session being handled.
        A session not `holding` the plugin lends it nothing: a detached console, `Transcript` and status row, and no catalog.
        """
        host, base = loaded.host, self._base
        if holding:
            host.console, host.conversation, host.status = base.console, base.conversation, base.status
        else:
            host.console, host.conversation, host.status = Console(quiet=True), Transcript(), Status()
        host.sessions = base.sessions if holding else None

    def holds(self, name: str, loaded: LoadedPlugin[DepsT]) -> bool:
        """Whether this session has `loaded` as its plugin `name`."""
        return self._loaded.get(name) is loaded

    def uses(self, name: str, loaded: LoadedPlugin[DepsT]) -> bool:
        """Whether a running turn or handler here still uses `loaded`, held or detached meanwhile."""
        return self.held and (self.holds(name, loaded) or loaded in self._lent)

    def detach(self, name: str, loaded: LoadedPlugin[DepsT]) -> None:
        """Take a process-scoped plugin out of this session without ending it."""
        if self.holds(name, loaded):
            self._drop(self._entries[name])
            if self.held:
                self._lent.append(loaded)

    def _with_override(self, name: str, declaration: PluginSettings) -> PluginSettings:
        """Apply any host-level per-plugin settings override without mutating saved declarations."""
        if (override := self._settings_overrides.get(name)) is None:
            return declaration
        return declaration.model_copy(update={'settings': {**declaration.settings, **override}})

    def _applied(self, entry: PluginEntry[DepsT]) -> tuple[PluginSettings, str | None]:
        """The declaration to load, without saved settings that need features this build lacks, and the notice.

        A dropped setting takes the shipped declaration's value, else the plugin's own default. Shipped
        and staged declarations are this build's own or the user's just now, so they are taken as they are.
        Host-level `settings_overrides` merge last, after feature requirements are applied.
        """
        saved = entry.declaration
        if entry.name in self._process.staged or entry.shipped or not saved.settings:
            return self._with_override(entry.name, saved), None
        shipped = self._project.get(entry.name) or self._process.builtin.get(entry.name)
        defaults = shipped.settings if shipped is not None and shipped.factory == saved.factory else {}
        requirements = stored_requirements(self._process.store.plugin_requirements(entry.name), saved.settings)
        applied = apply_requirements(saved.settings, requirements, defaults=defaults)
        if not applied.ignored:
            return self._with_override(entry.name, saved), None
        # Validated again so the declaration's own defaults, such as `Coder`'s `sub_agents`, apply.
        declaration = PluginSettings.model_validate({**saved.model_dump(), 'settings': applied.settings})
        return self._with_override(entry.name, declaration), ignored_notice(entry.name, applied.ignored)

    def _requirements(self, entry: PluginEntry[DepsT]) -> Requirements:
        """What the plugin declares for its settings: its host's, or the capability table's while it is not loaded."""
        if entry.loaded is not None:
            return entry.loaded.plugin.host.requirements
        return CAPABILITY_REQUIREMENTS.get(entry.declaration.factory, {})

    async def _failed_load(
        self,
        entry: PluginEntry[DepsT],
        plugin: Plugin[BaseModel, DepsT] | None,
        loaded: LoadedPlugin[DepsT] | None,
        module: ModuleType | None,
        displaced: list[Command],
    ) -> None:
        """Give a plugin that was built the `session_end` it would get on unload, then drop it and its drop-in `module`."""
        try:
            if plugin is not None:
                # Its own task keeps the handler's `CancelledError` apart from ours: the former is
                # reported, the latter propagates. The shield defers scope cancellation until cleanup
                # finishes; the `checkpoint()` below delivers it.
                with handling(self.live_session):  # The task copies the context: this session's end.
                    cleanup = asyncio.create_task(_end_failed_session(plugin))
                try:
                    with CancelScope(shield=True):
                        await asyncio.wait({cleanup})
                except asyncio.CancelledError:
                    cleanup.cancel()
                    await asyncio.wait({cleanup})
                    raise
                if (error := cleanup.result()) is not None:
                    self._report(entry.name, error, SessionEnd)
        finally:
            self._rollback(entry, displaced)
            self._process.forget_shared(entry.name, loaded=loaded)
            forget_file(module)
        await checkpoint()

    async def unload(self, name: str, *, reason: SessionEndReason = 'exit') -> None:
        """Drop everything the plugin registered, then fire `session_end`.

        During a turn the plugin is dropped now, but `session_end` waits for the turn to end:
        the running agent still uses the capabilities it bound when the turn started. A
        process-scoped plugin leaves every live session and ends after every running turn.
        """
        entry = self._entry(name)
        loaded = entry.loaded
        if loaded is None:
            return
        if loaded is self._process.shared(name):
            await self._process.unload_shared(name, reason=reason, origin=self)
            return
        # Dropped first, so a concurrent unload finds nothing left to end.
        self._drop(entry)
        if not self.retire(name, loaded, reason=reason):
            await self.end(name, loaded, reason=reason)

    def retire(self, name: str, loaded: LoadedPlugin[DepsT], *, reason: SessionEndReason) -> bool:
        """Hold back the end of an unloaded plugin until the running turn and handlers are over; `False` otherwise."""
        if not self.held:
            return False
        self._retired.append((name, loaded, reason))
        return True

    async def end(self, name: str, loaded: LoadedPlugin[DepsT], *, reason: SessionEndReason) -> None:
        """Fire `session_end` on an unloaded plugin, reporting a failure, unless another session's turn still holds it."""
        if not self._process.last_end(loaded):
            return
        try:
            with handling(self.live_session):
                await loaded.dispatch(SessionEnd(reason=reason))
        except Exception as exc:  # noqa: BLE001 -- unloading must finish even if the plugin misbehaves.
            self._report(name, exc, SessionEnd)
        self._process.release(loaded)

    @property
    def in_turn(self) -> bool:
        """Whether a turn is running, so plugin changes reach the agent only on the next prompt."""
        return self._turning

    @property
    def held(self) -> bool:
        """Whether a turn or a selection handler is running, so an unloaded plugin's end waits."""
        return bool(self._holds)

    @asynccontextmanager
    async def hold(self) -> AsyncGenerator[None]:
        """Hold back `session_end` for plugins unloaded meanwhile, then end them in order.

        A running agent run still uses the capabilities it bound, and a running handler still uses its
        plugin, so a plugin unloaded meanwhile ends once the last holder is done, even if it was
        cancelled. Everything else the plugin declared is gone at once.
        """
        self._holds += 1
        try:
            yield
        finally:
            self._holds -= 1
            if not self._holds:
                self._lent = []
                retired, self._retired = self._retired, []
                with CancelScope(shield=True):
                    for name, loaded, reason in retired:
                        await self.end(name, loaded, reason=reason)

    @asynccontextmanager
    async def turn(self) -> AsyncGenerator[None]:
        """Hold back `session_end` for plugins unloaded while a turn runs; see `hold`."""
        self._turning = True
        try:
            async with self.hold():
                yield
        finally:
            self._turning = False

    def _drop(self, entry: PluginEntry[DepsT]) -> None:
        if entry.loaded is not None:
            self._commands.unregister(entry.loaded.commands)
        entry.loaded = None
        self._loaded.pop(entry.name, None)
        self._suspended.pop(entry.name, None)
        self._from_settings.pop(entry.name, None)
        self._guards.pop(entry.name, None)
        self._servers.pop(entry.name, None)
        self._deferred.discard(entry.name)
        self._groups.pop(entry.name, None)
        if entry.name in self._appending:
            self._appending[entry.name] = {}

    async def restart(self, *, project: Sequence[PluginSettings]) -> None:
        """Load every session-scoped plugin again, with `project` as the project file's declarations.

        As Pax starting in another directory would: what a plugin read from `host.directory`
        is read again. Process-scoped plugins, which no session's directory decides, stay loaded
        (so `web` keeps its page, and `observability` what it read at launch, such as the Git email),
        and their capabilities come after the others'.
        """
        before = set(self._loaded)
        kept = [name for name in self._loaded if self._is_shared(name)]
        # The conversation goes on, so each plugin keeps its mode.
        carried = {name: name in self._deferred for name in self._loaded if name not in kept}
        for name in reversed(list(self._loaded)):
            if name not in kept:
                await self.unload(name)
        self._project = canonical_plugin_declarations(project)
        self._carried.update(carried)
        try:
            # Not `load_all()`: a plugin only the new directory declares joins a conversation that may have begun.
            await self._load_all(fresh=False, before=before)
        finally:
            for name in carried:
                self._carried.pop(name, None)
        for name in [name for name in self._loaded if name in kept]:
            self._loaded[name] = self._loaded.pop(name)

    def _is_shared(self, name: str) -> bool:
        """Whether this session's `name` is a process-scoped plugin."""
        loaded = self._loaded.get(name)
        return loaded is not None and loaded is self._process.shared(name)

    async def close(self, reason: SessionEndReason) -> None:
        """Unload every plugin, last loaded first, as the session ends; process-scoped ones only leave it.

        Once no live session remains, the process-scoped plugins end too.
        """
        for name in reversed(list(self._loaded)):
            if self._is_shared(name):
                self.detach(name, self._loaded[name])
            else:
                await self.unload(name, reason=reason)
        self._process.leave(self)
        if not self._process.sessions:
            await self._process.close(reason, origin=self)

    def handles(self, event: type[HostEvent]) -> bool:
        """Whether a loaded plugin handles `event`, so a caller can skip building one that nothing reads."""
        return any(plugin_handles(loaded, event) for loaded in self._loaded.values())

    async def fire(self, event: HostEvent) -> None:
        """Dispatch to every loaded plugin. `turn_start` fails closed; the rest report and continue.

        Process-scoped plugins get it as this session's, with `host.live.current()` naming it.
        Conversation changes restore plugin modes; deletions clear stored modes for that conversation.
        """
        if isinstance(event, ConversationDeleted):
            self._process.store.clear_deferred_plugins(event.conversation_id)
            if event.conversation_id == self._moded_for:
                self._restore_modes()
        if isinstance(event, ConversationChanged) and event.conversation_id != self._moded_for:
            self._moded_for = event.conversation_id
            self._restore_modes()
        with handling(self.live_session):
            for name, loaded in list(self._loaded.items()):
                try:
                    await loaded.dispatch(event)
                except Exception as exc:
                    if isinstance(event, TurnStart):
                        raise PluginError(name, exc) from exc
                    self._report(name, exc, type(event))

    @contextmanager
    def _keep_slot(self, name: str) -> Generator[None]:
        order = list(self._loaded)
        if name in self._loaded:
            self._carried[name] = name in self._deferred
        try:
            yield
        finally:
            self._carried.pop(name, None)
            self._loaded = {key: self._loaded[key] for key in order if key in self._loaded} | self._loaded

    async def follow(self, name: str, *, again: bool) -> None:
        """Catch up with a change another session made to `name`: load, unload, or load it again here.

        `again` loads it again if it stays loaded. A failure is reported here, as at startup. A running
        turn keeps what it bound, as for a change made in this session. A running process-scoped plugin
        already tried to join here, so only what it no longer includes is loaded.
        """
        entry = next((entry for entry in self.entries() if entry.name == name), None)
        if entry is None:
            return
        if self._process.shared(name) is None:
            try:
                with self._keep_slot(name) if again else nullcontext():
                    await self._catch_up(entry, again=again)
            except PluginError as exc:
                self._console.print(terminal_plain_text(str(exc)), style=theme.color(theme.ERROR), markup=False)
        await self._load_released(entry)

    async def _catch_up(self, entry: PluginEntry[DepsT], *, again: bool) -> None:
        """Unload `entry` if it is no longer wanted or `again`, then load it if it is wanted and free to load."""
        name, was_loaded = entry.name, entry.loaded is not None
        if was_loaded and (again or not self.wanted(entry)):
            await self.unload(name)
        now = next((entry for entry in self.entries() if entry.name == name), None)
        if now is not None and self.wanted(now) and now.loaded is None and now.included_in is None:
            await self.load(name, reason='reloaded' if again and was_loaded else 'enabled')

    def _report(self, name: str, error: BaseException, event: type[HostEvent]) -> None:
        """Show a plugin handler's failure, which Pax carries on from, and record it as a handled error."""
        message = terminal_plain_text(str(PluginError(name, error)))
        self._console.print(message, style=theme.color(theme.ERROR), markup=False)
        telemetry.handled_error('Plugin {plugin!r} failed handling {event}', error, plugin=name, event=event.__name__)

    async def enable(self, name: str) -> None:
        """Remember the plugin as enabled and load it now, in every live session."""
        await self._process.change(name, lambda: self._enable(name), origin=self, again=False)

    async def _enable(self, name: str) -> None:
        entry = self._entry(name)
        _check_not_included(entry)
        _requested('enable', name)
        self._process.allow(name)
        # A project's declaration is never loaded this way: only the approval below lets it run, as `-x` refuses it.
        if name not in self._project and not entry.declaration.enabled and self._entry(name).declaration.enabled:
            # Only a launch limited to `only` held it off, so its own declaration loads and nothing is saved:
            # a saved copy would outrank a built-in or drop-in declaration from then on.
            await self._load_enabled(entry)
            return
        declaration = entry.declaration.model_copy(update={'enabled': True})
        await to_thread.run_sync(lambda: self._process.approve(name, declaration, self._workspace()))
        self._process.store.save_plugin(declaration, requires=self._requirements(entry))
        await self._load_enabled(entry)

    async def _load_enabled(self, entry: PluginEntry[DepsT]) -> None:
        """Load an enabled declaration and remember requirements learned from its plugin."""
        await self.load(entry.name, reason='enabled')
        # `load` refreshed the entries; only a loaded plugin can say what its settings need.
        loaded = self._entries[entry.name].loaded
        host = loaded.plugin.host if loaded is not None else None
        if host is not None and host.requirements:
            # The pre-load declaration: the refreshed entry may describe a replacement saved during the load.
            self._process.store.update_plugin_requirements(entry.declaration, requires=host.requirements)

    async def disable(self, name: str) -> None:
        """Unload the plugin now, in every live session, and remember it as disabled."""
        await self._process.change(name, lambda: self._disable(name), origin=self, again=False)

    async def _disable(self, name: str) -> None:
        entry = self._entry(name)
        _requested('disable', name)
        requires = self._requirements(entry)
        await self.unload(name)
        # Disabled on purpose: a session started later in this launch doesn't load it again.
        self._process.launch -= {name}
        self._process.store.save_plugin(entry.declaration.model_copy(update={'enabled': False}), requires=requires)
        await self._load_released(entry)

    async def remove(self, name: str) -> str:
        """Unload the plugin and forget its saved declaration; a shipped declaration comes back as declared."""
        return await self._process.change(name, lambda: self._remove(name), origin=self, again=True)

    async def _remove(self, name: str) -> str:
        entry = self._entry(name)
        _requested('remove', name)
        requires = self._requirements(entry)
        was_loaded = entry.loaded is not None
        drop_in = checkout = forgot = False
        # A relative path never names a drop-in, only an approval saved before paths were anchored: forget it.
        if entry.path is not None and entry.path.is_absolute() and not entry.shipped:
            # Unrelated file plugins remain removable even when the drop-in directory cannot be resolved.
            checkout = entry.path.parent.parent.name == CHECKOUTS_DIR and entry.path.parent == await to_thread.run_sync(
                checkout_dir, self.plugins_dir, name
            )
            drop_in = not checkout
        if not drop_in:
            # Before anything changes, so a credential that cannot be forgotten leaves a removal to retry.
            forgot = await self._forget_credentials(entry)
        await self.unload(name)
        # Removed on purpose, like a disable: a session started later in this launch doesn't load it again.
        self._process.launch -= {name}
        checkout_notice = (
            f' Checkout kept at {entry.path.parent}. Delete that directory before reinstalling from Git.'
            if checkout and entry.path is not None
            else ''
        )
        if drop_in:
            self._process.store.save_plugin(entry.declaration.model_copy(update={'enabled': False}), requires=requires)
            await self._load_released(entry)
            return f'Disabled {name}. Delete {entry.path} to remove the plugin itself.'
        self._process.store.delete_plugin(name)
        shipped = self._project.get(name) or self._process.builtin.get(name)
        # Read the restored entry, not `shipped`: a `--minimal` launch shows it disabled until `/plugins enable`.
        if shipped is not None and (restored := self._entry(name)).declaration.enabled and restored.included_in is None:
            await self.load(name, reason='reloaded' if was_loaded else 'enabled')
        else:
            await self._load_released(entry)
        if shipped is None:
            # Gone for good: an `only` limit handed to the next build must not name it.
            self._process.disallow(name)
            return f'Removed {name}.{checkout_notice}'
        origin = 'declared by the project' if name in self._project else 'built in'
        reset = f'{name} is {origin}; restored its defaults'
        if forgot:
            reset += ' and forgot its sign-ins and key choices'
        return f'{reset}. Use /plugins disable {name} to turn it off.{checkout_notice}'

    async def _forget_credentials(self, entry: PluginEntry[DepsT]) -> bool:
        """Forget the plugin's `credentials` that no other enabled plugin lists, nor one loaded in any live session.

        Whether it listed any to forget, stored or not.

        Another session's instance of this plugin goes with it. A list, since a third-party sign-in may not be hashable.
        """
        loaded = [
            type(plugin.plugin).credentials
            for session in (self, *self._process.sessions)
            for other, plugin in session._loaded.items()
            if other != entry.name
        ]
        enabled = [
            self._credentials(other) or ()
            for other in self.entries()
            if other.name != entry.name and other.loaded is None and other.declaration.enabled
        ]
        kept = [_account(credential) for listed in (*loaded, *enabled) for credential in listed]
        owned = self._credentials(entry)
        if owned is None:  # The declaration still goes.
            self._console.print(
                terminal_plain_text(
                    f'Could not read the sign-ins {entry.name} keeps; sign out of its services yourself.'
                ),
                style=theme.color(theme.WARNING),
                markup=False,
            )
            owned = ()
        forgotten = [credential for credential in owned if _account(credential) not in kept]
        await to_thread.run_sync(_forget, forgotten)
        return bool(forgotten)

    def _credentials(self, entry: PluginEntry[DepsT]) -> Sequence[KeySlot | SignInMethod] | None:
        """The `Plugin.credentials` remove forgets: a loaded plugin's, or one a module declaration names.

        A drop-in file, a Git checkout or a project's declaration that is not loaded is not imported. `None` when
        the declaration no longer imports.
        """
        if entry.loaded is not None:
            return type(entry.loaded.plugin).credentials
        if entry.path is not None or entry.project:
            return ()
        try:
            return credentials(
                self._process.import_module(entry.name, entry.declaration, fresh=False), entry.declaration
            )
        except Exception:  # noqa: BLE001 -- any import failure: the caller decides what it means.
            return None

    def _includes(self, entry: PluginEntry[DepsT], loaded: LoadedPlugin[DepsT]) -> frozenset[str]:
        """The factories a loaded plugin includes, given the capabilities it actually binds."""
        bound: list[AbstractCapability[DepsT]] = [
            capability for capability in loaded.capabilities if isinstance(capability, AbstractCapability)
        ]
        return frozenset(
            other for other, kind in self._includable(entry, loaded).items() if any(binds(cap, kind) for cap in bound)
        )

    def _includable(self, owner: PluginEntry[DepsT], loaded: LoadedPlugin[DepsT] | None = None) -> Mapping[str, Binds]:
        """`INCLUDED` for `owner`, plus every other plugin shaping the context in its `SOLE_CONTEXT` mode.

        Without `loaded`, as when `owner` was just unloaded, whatever either mode could include.
        """
        factory = owner.declaration.factory
        included = INCLUDED.get(factory, {})
        if (sole := SOLE_CONTEXT.get(factory)) is None:
            return included
        kind, mode = sole
        if loaded is not None and getattr(loaded.plugin.settings, mode, False) is not True:
            return included
        entries = self._entries.values()
        spared = {factory} | {
            entry.declaration.factory
            for entry in entries
            if entry.name in self.kept or (entry.path is None and not entry.project and not self._shapes_context(entry))
        }
        shaping = {entry.declaration.factory for entry in entries if self._shapes_context(entry)} - spared
        return {**dict.fromkeys(shaping, kind), **included}

    def _shapes_context(self, entry: PluginEntry[DepsT]) -> bool:
        """The entry's `Plugin.shapes_context`; a drop-in, a project's declaration, or one that won't import shapes it."""
        if entry.path is not None or entry.project:
            return True
        if entry.loaded is not None:
            return type(entry.loaded.plugin).shapes_context
        factory = entry.declaration.factory
        if (known := self._shaping.get(factory)) is None:
            try:
                module = self._process.import_module(entry.name, entry.declaration, fresh=False)
                known = shapes_context(module, entry.declaration)
            except Exception:  # noqa: BLE001 -- one that can't be read is held off, as an unknown plugin is.
                known = True
            self._shaping[factory] = known
        return known

    async def _load_released(self, owner: PluginEntry[DepsT]) -> None:
        """Load the enabled plugins `owner` could include that it no longer keeps off."""
        included = self._includable(owner)
        for entry in self.registration_order():
            # From what is loaded now: one loaded earlier in this loop may include the next.
            if (
                entry.declaration.factory in included
                and self.wanted(entry)
                and included_by(entry.declaration.factory, self._loaded_includes()) is None
            ):
                # Like `load_all`: one that fails is reported and keeps its error, and the rest still load.
                try:
                    await self.load(entry.name, reason='enabled')
                except PluginError as exc:
                    self._console.print(
                        terminal_plain_text(str(exc)),
                        style=theme.color(theme.ERROR),
                        markup=False,
                    )

    async def reload(self, name: str) -> None:
        """Unload, re-import the module, and load again, in every live session."""
        await self._process.change(name, lambda: self._reload(name, reason='reloaded'), origin=self, again=True)

    async def reload_here(
        self,
        name: str,
        *,
        by: AgentCapability[DepsT] | None = None,
        refuse: Callable[[], str | None] | None = None,
        path: Path | None = None,
    ) -> None:
        """`reload` in this session only, for a load the model asked for through capability `by`.

        A process-scoped plugin is refused, and so is the load once `by`'s plugin is unloaded, when `refuse`,
        checked under the same lock, returns a reason, or when the file found as `name` is no longer `path`.
        """
        async with self._process.changing:
            if refuse is not None and (reason := refuse()) is not None:
                raise ValueError(reason)
            # Under the lock, so a user's reload of a shared plugin, or disable of `by`'s, can't be mid-way.
            if by is not None and not any(by in loaded.capabilities for loaded in self._loaded.values()):
                raise ValueError('The plugin that asked for this load was unloaded.')
            if self._process.shared(name) is not None:
                raise _SharedOnly(name)
            self._session_only = (name, path)
            try:
                await self._reload(name, reason='requested')
            except PluginError as exc:
                if isinstance(exc.__cause__, _SharedOnly):
                    raise exc.__cause__ from None
                raise
            finally:
                self._session_only = None

    async def _reload(self, name: str, *, reason: SessionStartReason) -> None:
        if not self.wanted(self._entry(name)):
            raise ValueError(f'Plugin {name} is disabled; enable it before reloading.')
        _requested('reload', name)
        await self._load_again(name, fresh=True, reason=reason)

    async def _load_again(self, name: str, *, reason: SessionStartReason, fresh: bool = False) -> None:
        """Unload and load again, then load what it no longer includes, also when loading fails."""
        try:
            with ExitStack() as stack:
                sessions = self._process.sessions if self._is_shared(name) else (self,)
                for session in sessions:
                    stack.enter_context(session._keep_slot(name))
                await self.unload(name)
                await self.load(name, fresh=fresh, reason=reason)
        finally:
            # New settings may change what it includes, such as `coder` with `sub_agents` off.
            await self._load_released(self._entry(name))

    async def configure(self, name: str) -> str:
        """Open the plugin's settings menu, then load it again if its saved settings changed."""
        _requested('configure', name)
        async with self._settings_open(name) as loaded:
            if loaded.plugin.settings_menu() is None:
                raise ValueError(f'Plugin {name} has no settings menu; replace its declaration with /plugins add.')
            return await loaded.plugin.configure()

    @asynccontextmanager
    async def _settings_open(self, name: str, *, locked: bool = False) -> AsyncGenerator[LoadedPlugin[DepsT]]:
        """The loaded plugin, its menu held open for the block; afterwards it loads again if its saved settings changed.

        That reload takes the change lock unless `locked` says the caller holds it, and is skipped once another
        session has disabled, removed or included the plugin.
        """
        entry = self._entry(name)
        _check_not_included(entry)
        loaded = entry.loaded
        if loaded is None:
            raise ValueError(f'Plugin {name} is not loaded; enable it before configuring.')
        editing = self._process.editing
        if name in editing:
            raise ValueError(f'The settings menu of {name} is already open; finish there first.')
        editing.add(name)
        before = entry.declaration.settings
        try:
            yield loaded
        finally:
            editing.discard(name)
            # Also when the menu fails after saving, so the running plugin matches what is saved.
            if self._reload_due(name, before):
                with CancelScope(shield=True):
                    async with nullcontext() if locked else self._process.changing:
                        if self._reload_due(name, before):
                            await self._process.followed(
                                name, lambda: self._load_again(name, reason='reloaded'), origin=self, again=True
                            )

    def _reload_due(self, name: str, before: Mapping[str, JsonValue]) -> bool:
        """Whether `name` is still wanted, not included, and saved with settings other than `before`."""
        entry = next((entry for entry in self.entries() if entry.name == name), None)
        return (
            entry is not None
            and self.wanted(entry)
            and entry.included_in is None
            and entry.declaration.settings != before
        )

    def listing(self) -> list[PluginInfo]:
        """Every plugin as `/plugins` shows it, for `host.plugins`; see `PluginCatalog`."""
        active = self._raw_active_capabilities()
        return [
            _info(
                entry,
                yielded_to=yielded_to(
                    entry.declaration.factory, active, self._factory, agent_yields=self._agent_yields
                ),
            )
            for entry in self.entries()
        ]

    async def save_settings(self, name: str, settings: BaseModel) -> None:
        """Save a loaded plugin's settings through its host, then load it again if they changed, as `configure` does."""
        async with self._process.changing, self._settings_open(name, locked=True) as loaded:
            model = loaded.plugin.settings_type
            if model is NoSettings:
                raise ValueError(f'Plugin {name} takes no settings.')
            if not isinstance(settings, model):
                raise TypeError(f'Plugin {name} takes {model.__name__}, not {type(settings).__name__}.')
            _requested('configure', name)
            loaded.plugin.host.save_settings(settings)

    def loaded_settings(self, model: type[ModelT]) -> ModelT | None:
        """The settings of the first loaded plugin whose settings are a `model`, or `None` when none is.

        `/plugins reload` imports a plugin's module again, which defines its settings class again, so the settings
        match `model` by the class's module and name, and are validated into `model`.
        """
        key = (model.__module__, model.__qualname__)
        return next(
            (
                model.model_validate(settings.model_dump())
                for loaded in self._loaded.values()
                if (type(settings := loaded.plugin.settings).__module__, type(settings).__qualname__) == key
            ),
            None,
        )

    def settings_menu(self, name: str) -> SettingsMenu | None:
        """A loaded plugin's declared settings menu, for `host.plugins`; see `PluginCatalog`."""
        loaded = self._loaded.get(name)
        return None if loaded is None else loaded.plugin.settings_menu()

    def side_panels(self) -> dict[str, tuple[SidePanel, ...]]:
        """Loaded plugins' side panels, for `host.plugins`; see `PluginCatalog`."""
        return {name: loaded.side_panels for name, loaded in self._loaded.items() if loaded.side_panels}

    async def edit_settings(self, name: str, edit: Callable[[SettingsMenu], Awaitable[ResultT]]) -> ResultT:
        """Edit through a loaded plugin's declared menu, then load it again if its settings changed; see `PluginCatalog`."""
        async with self._settings_open(name) as loaded:
            menu = loaded.plugin.settings_menu()
            if menu is None:
                raise ValueError(f'Plugin {name} declares no settings menu.')
            _requested('configure', name)
            return await edit(menu)

    def configurable(self, name: str) -> bool:
        """Whether the plugin is loaded and declares a settings menu."""
        loaded = self._entry(name).loaded
        return loaded is not None and loaded.plugin.settings_menu() is not None

    async def _configure_new(self, name: str, message: str) -> str:
        """After enable or add, open a newly loaded plugin's settings menu, if it has one."""
        if not self.configurable(name):
            return message
        return f'{message}\n{await self.configure(name)}'

    async def _add(self, rest: list[str]) -> str:
        """Back `/plugins add`, replacing a shipped declaration with the same id."""
        name = rest[0] if rest else ''  # No id matches '', so `added_plugin` reports the usage error.
        async with self._process.changing:
            existing = next((entry for entry in self.entries() if entry.name == name), None)
            if existing is not None and not existing.shipped:
                raise ValueError(f'Plugin {name} already exists; remove its declaration before replacing it.')
            # Settings are plaintext, so they are saved only once the plugin accepts them: settings it
            # rejects, perhaps a pasted secret, never reach the store.
            staged = self._process.staged
            staged[name] = added_plugin(['add', *rest])
            try:
                # Like `enable`, refuse an included plugin before unloading anything, and save nothing.
                _check_not_included(self._entry(name))
                try:
                    await self._load_staged(name, existing)
                except PluginSettingsError:
                    raise  # Nothing saved: the other sessions keep what they have.
                except Exception:
                    if name not in staged:  # Saved before failing, so the other sessions load it too.
                        await self._process.follow(name, origin=self, again=True)
                    raise
                await self._process.follow(name, origin=self, again=True)
            finally:
                staged.pop(name, None)
        if existing is None:
            return await self._configure_new(name, f'Added and loaded {name}.')
        kind = 'project' if existing.project else 'built-in'
        return await self._configure_new(name, f'Replaced {kind} {name}.')

    async def _load_staged(self, name: str, existing: PluginEntry[DepsT] | None) -> None:
        """Load the staged declaration of `name` in place of `existing`, saving it unless it rejects its settings."""
        staged, store = self._process.staged, self._process.store
        loaded = existing is not None and existing.loaded is not None
        if existing is not None:
            await self.unload(name)
        try:
            await self.load(name, reason='reloaded' if loaded else 'enabled')
        except PluginSettingsError:
            del staged[name]
            if loaded:
                await self.load(name, reason='reloaded')
            raise
        except BaseException:
            requires = self._requirements(self._entry(name))
            store.save_plugin(staged.pop(name), requires=requires)
            raise
        requires = self._requirements(self._entry(name))
        store.save_plugin(staged.pop(name), requires=requires)
        self._process.allow(name)
        _requested('add', name)

    async def command(self, args: list[str]) -> str:
        """Back `/plugins` with arguments; changes apply now and are saved.

        During a turn, a change to what the agent gets says that it waits for the next prompt.
        """
        before = self.capabilities()
        message = await self._command(args)
        after = self.capabilities()
        if self.in_turn and (len(after) != len(before) or any(new is not old for new, old in zip(after, before))):
            return f'{message}\n{TURN_NOTICE}'
        return message

    async def _command(self, args: list[str]) -> str:
        if not args or args == ['list']:
            return (
                '\n'.join(f'{entry.name}: {entry.source} ({entry.state})' for entry in self.entries()) or 'No plugins.'
            )
        action, *rest = args
        if action == 'add' and not rest:
            raise ValueError(ADD_USAGE)
        if action == 'add' and len(rest) == 1:
            return await self._add_git(rest[0])
        if rest:
            rest[0] = canonical_plugin_id(rest[0])
        if action == 'add':
            return await self._add(rest)
        if len(rest) != 1:
            raise ValueError(SESSION_PLUGINS_USAGE)
        name = rest[0]
        if action == 'remove':
            return await self.remove(name)
        if action == 'configure':
            return await self.configure(name)
        if action == 'enable' and self._entry(name).loaded is None:
            await self.enable(name)
            return await self._configure_new(name, self._with_notice(name, f'Enabled {name}.'))
        actions = {
            'enable': (self.enable, 'Enabled'),
            'disable': (self.disable, 'Disabled'),
            'reload': (self.reload, 'Reloaded'),
        }
        if action not in actions:
            raise ValueError(f'Unknown plugins action: {action}')
        run, past = actions[action]
        await run(name)
        return self._with_notice(name, f'{past} {name}.')

    async def _add_git(self, source: str) -> str:
        """Back `/plugins add GIT_URL`: check out the repository, save its declaration, and load it."""
        async with AsyncExitStack() as locked:
            async with install_git_plugin(
                source, plugins_dir=self.plugins_dir, names=[entry.name for entry in self.entries()]
            ) as declaration:
                # Taken once cloned, so a slow clone holds up no other change.
                await locked.enter_async_context(self._process.changing)
                if any(entry.name == declaration.id for entry in self.entries()):
                    raise ValueError(f'Plugin {declaration.id} already exists; it has not been changed.')
                self._process.store.save_plugin(declaration, overwrite=False)
            self._process.allow(declaration.id)
            _requested('add', declaration.id)
            entry = self._entry(declaration.id)
            await self._process.followed(declaration.id, lambda: self._load_enabled(entry), origin=self, again=False)
        return await self._configure_new(declaration.id, f'Added and loaded {declaration.id}.')

    def _with_notice(self, name: str, message: str) -> str:
        """`message`, then the plugin's ignored-settings notice when its last load had one."""
        ignored = self._entry(name).ignored
        return f'{message}\n{ignored}' if ignored else message


PluginLoader = SessionPlugins
"""The former name of `SessionPlugins`, which tests still use."""


class _HerePlugins(Generic[DepsT]):
    """A process-scoped plugin's `host.plugins`: the `PluginCatalog` of the session being handled."""

    def __init__(self, here: Callable[[], SessionPlugins[DepsT]]) -> None:
        self._here = here

    def listing(self) -> list[PluginInfo]:
        return self._here().listing()

    async def enable(self, name: str) -> None:
        await self._here().enable(name)

    async def disable(self, name: str) -> None:
        await self._here().disable(name)

    async def reload(self, name: str) -> None:
        await self._here().reload(name)

    async def save_settings(self, name: str, settings: BaseModel) -> None:
        await self._here().save_settings(name, settings)

    def settings_menu(self, name: str) -> SettingsMenu | None:
        return self._here().settings_menu(name)

    def side_panels(self) -> dict[str, tuple[SidePanel, ...]]:
        return self._here().side_panels()

    async def edit_settings(self, name: str, edit: Callable[[SettingsMenu], Awaitable[ResultT]]) -> ResultT:
        return await self._here().edit_settings(name, edit)


class _UnknownPlugin(LookupError, ValueError):
    """No plugin has the name: a `LookupError`, as in the other catalogs, and a `ValueError`, as it was."""


class _SharedOnly(ValueError):
    """`reload_here` refused a process-scoped plugin, which only the user reloads."""

    def __init__(self, name: str) -> None:
        super().__init__(f'Plugin {name} is shared by every session; reload it with /plugins reload {name}.')


def _without_overrides(
    settings: dict[str, JsonValue],
    saved: Mapping[str, JsonValue],
    overrides: Mapping[str, JsonValue] | None,
) -> dict[str, JsonValue]:
    """Restore `saved` values for host-overridden keys so saving never persists a host override."""
    if not overrides:
        return settings
    cleaned = {key: value for key, value in settings.items() if key not in overrides}
    for key in overrides:
        if key in saved:
            cleaned[key] = saved[key]
    return cleaned


def _save(
    process: ProcessPlugins[DepsT],
    entry: PluginEntry[DepsT],
    host: PluginHost[DepsT],
    settings: dict[str, JsonValue],
    *,
    launched: bool,
    overrides: Mapping[str, JsonValue] | None = None,
) -> None:
    """Persist a host's saved settings, or, while `/plugins add` is trying them, update what it will save.

    Saved values this build ignored are written back unchanged, with their tags: it cannot judge them.
    Host-level `settings_overrides` are not persisted; any saved values for those keys stay intact.
    A plugin `launched` for this launch only leaves the saved declaration as enabled or disabled as it is.
    """
    update: dict[str, object] = {'settings': settings, 'enabled': True}
    store = process.store
    staged = process.staged.get(entry.name)
    if staged is not None:
        update['settings'] = _without_overrides(settings, staged.settings, overrides)
        process.staged[entry.name] = staged.model_copy(update=update)
        return
    # The declaration saved now, not at load: another Pax process may have replaced it since.
    stored = process.stored(entry.name)
    cleaned = _without_overrides(settings, (stored or entry.declaration).settings, overrides)
    if launched:
        update['enabled'] = (stored or entry.declaration).enabled
    if stored is None:
        update['settings'] = cleaned
        store.save_plugin(entry.declaration.model_copy(update=update), requires=host.requirements)
        return
    tags = stored_requirements(store.plugin_requirements(entry.name), stored.settings)
    update['settings'] = {**cleaned, **withheld(stored.settings, tags)}
    store.save_plugin(stored.model_copy(update=update), requires=host.requirements)


def _check_not_included(entry: PluginEntry[DepsT]) -> None:
    """Refuse to turn on a plugin that the agent or a loaded plugin already includes."""
    if entry.included_in == AGENT_OWNER:
        raise ValueError(f'{entry.name} is already provided by the agent.')
    if (owner := entry.included_in) is not None and (mode := entry.included_by_mode) is not None:
        raise ValueError(
            f"{entry.name} is held off by {owner}'s {mode} mode; turn {mode} mode off in /plugins configure {owner} "
            'to use it.'
        )
    if owner is not None:
        raise ValueError(f'{entry.name} is included in {owner}; disable {owner} to use it.')


def _has_render(plugin: Plugin[BaseModel, DepsT]) -> bool:
    """Whether `plugin` overrides `render`."""
    return type(plugin).render is not Plugin.render


def _has_render_task(plugin: Plugin[BaseModel, DepsT]) -> bool:
    """Whether `plugin` overrides `render_task`."""
    return type(plugin).render_task is not Plugin.render_task


def _info(entry: PluginEntry[DepsT], *, yielded_to: str | None = None) -> PluginInfo:
    """A `/plugins` row for `host.plugins`, with the settings model and saved settings of a loaded plugin."""
    loaded = entry.loaded
    model = loaded.plugin.settings_type if loaded is not None else NoSettings
    settings = loaded.plugin.current_settings() if loaded is not None and model is not NoSettings else None
    declared = loaded is not None and loaded.plugin.settings_menu() is not None
    return PluginInfo(
        name=entry.name,
        description=describe(entry.declaration.factory, entry.path),
        origin=entry.origin,
        source=entry.declaration.factory if entry.path is None else str(entry.path),
        status=entry.status,
        included_in=entry.included_in,
        yielded_to=yielded_to,
        error=entry.error,
        notice=entry.ignored,
        provides=plugin_summary(loaded) if loaded is not None else '',
        settings_menu=declared,
        settings_model=None if settings is None else model,
        settings=settings,
    )


def _account(credential: KeySlot | SignInMethod) -> object:
    """What `credential` forgets: its credential-store account where Pax knows it, else the object itself."""
    if isinstance(credential, KeySlot):
        return credential.storage_account
    if isinstance(credential, OAuthSignIn):
        return token_account(credential.name)
    if isinstance(credential, PKCESignIn):
        return credential.account
    return credential


def _forget(owned: Sequence[KeySlot | SignInMethod]) -> None:
    for credential in owned:
        if isinstance(credential, KeySlot):
            credential.clear()
        else:
            credential.sign_out()


def _requested(action: str, name: str) -> None:
    """UI telemetry for an action on a plugin known to exist (never a mistyped name), before disabling `observability`."""
    telemetry.record('plugin {plugin} {action}', plugin=name, action=action)


def _module_absent(entry: PluginEntry[DepsT], error: BaseException) -> bool:
    """Whether the plugin's own module (or a parent package) is missing, not one of its imports."""
    if entry.path is not None or not isinstance(error, ModuleNotFoundError) or error.name is None:
        return False
    module_name = entry.declaration.factory.partition(':')[0]
    return module_name == error.name or module_name.startswith(f'{error.name}.')


async def _end_failed_session(plugin: Plugin[BaseModel, DepsT]) -> BaseException | None:
    """Return the handler's failure rather than raising it."""
    try:
        with fail_after(FAILED_SESSION_END_TIMEOUT):
            await plugin.on_session_end(SessionEnd(reason='error'))
    except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- reported by the caller.
        return exc
    return None


def plugin_handles(loaded: LoadedPlugin[DepsT], event: type[HostEvent]) -> bool:
    """Whether `loaded`'s plugin overrides the `on_*` method for `event`, rather than inheriting the no-op."""
    name = _HANDLERS[event]
    return getattr(type(loaded.plugin), name) is not getattr(Plugin, name)


def plugin_summary(loaded: LoadedPlugin[DepsT]) -> str:
    """One line for the `/plugins` menu, naming only what `loaded` contributes."""
    plugin_type = type(loaded.plugin)
    has_render = plugin_type.render is not Plugin.render or plugin_type.render_task is not Plugin.render_task
    counts = (
        (len(list(loaded.commands)), 'command', 'commands'),
        (sum(plugin_handles(loaded, event) for event in _HANDLERS), 'hook', 'hooks'),
        (len(loaded.capabilities), 'capability', 'capabilities'),
        (int(has_render), 'renderer', 'renderers'),
        (len(loaded.status_segments), 'status segment', 'status segments'),
        (len(loaded.spinners), 'spinner', 'spinners'),
        (len(loaded.model_providers), 'model provider', 'model providers'),
        (len(loaded.logins), 'login', 'logins'),
        (len(loaded.side_panels), 'side panel', 'side panels'),
    )
    parts = [f'{count} {one if count == 1 else many}' for count, one, many in counts if count]
    return ', '.join(parts) or 'nothing yet'


def plugin_tool_names(loaded: LoadedPlugin[DepsT]) -> list[str] | None:
    """The function tools `loaded`'s capabilities declare, by the names the model sees, without running anything.

    `None` when some of the names can't be told before a run, so a list is never missing a tool: a capability
    or toolset function, built per run; a toolset other than a `FunctionToolset`, such as an MCP server;
    a wrapper toolset, such as `prefixed()`, that can rename its tools; or a capability whose `get_toolset`
    fails before `for_agent` binds it.
    """
    capabilities: list[AbstractCapability[DepsT]] = []
    for contributed in loaded.capabilities:
        # A capability function builds its capability per run, so its tools aren't known yet.
        if callable(contributed):
            return None
        contributed.apply(capabilities.append)
    names: list[str] = []
    return names if all(_declared_tool_names(found, names) for found in capabilities) else None


def _declared_tool_names(capability: AbstractCapability[DepsT], names: list[str]) -> bool:
    """Add the function tools `capability` declares to `names`; `False` if they can't be told before a run."""
    try:
        declared = capability.get_toolset()
    except Exception:
        # Only informational, so a capability that can't answer before `for_agent` never fails a launch.
        # The type only: a capability's repr can hold credentials, such as an MCP server's headers.
        _LOGGER.debug('Could not list the tools of %s before a run', type(capability).__name__, exc_info=True)
        return False
    # A toolset function builds its toolset per run, so its tools aren't known yet.
    return declared is None or (not callable(declared) and _toolset_tool_names(declared, names))


def _toolset_tool_names(toolset: AbstractToolset[DepsT], names: list[str]) -> bool:
    """Add `toolset`'s function tools to `names`; `False` for any toolset that isn't made of `FunctionToolset`s."""
    if isinstance(toolset, CombinedToolset):
        return all(_toolset_tool_names(member, names) for member in toolset.toolsets)
    if not isinstance(toolset, FunctionToolset):
        # A wrapper can rename its tools, and another toolset, such as an MCP server, lists them only in a run.
        return False
    names.extend(name for name in toolset.tools if name not in names)
    return True
