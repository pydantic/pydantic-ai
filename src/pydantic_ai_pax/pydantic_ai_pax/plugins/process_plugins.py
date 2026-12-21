"""The plugins of one Pax process: declarations, the changes `/plugins` makes, imports, and process-scoped plugins.

Each live session's `SessionPlugins` (`loader.py`) joins the process's one `ProcessPlugins`. A change
made from one session, such as `/plugins disable NAME`, runs there under the process's change lock;
every other live session then follows it, each keeping the plugins its running turn started with.

A plugin with `scope = 'process'` is built once, by the first session that loads it, and joins every
live session; `on_session_start` and `on_session_end` reach it once. `LiveSessions` lists the sessions.
"""

import hashlib
import importlib
import logging
import os
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar

from anyio import Lock
from pydantic import JsonValue
from rich.console import Console
from termflow.tui.completion import Completion

from pydantic_ai.messages import BinaryContent
from pydantic_ai_pax.config import PluginSettings
from pydantic_ai_pax.config.hooks import HOOKS_FACTORY, HooksSettings
from pydantic_ai_pax.config.private_files import read_regular_file
from pydantic_ai_pax.config.settings_store import (
    SettingsStore,
    canonical_plugin_declarations,
    canonical_plugin_id,
    file_sha256,
)
from pydantic_ai_pax.plugins import (
    Conversation,
    DepsT,
    ForkInfo,
    LiveSession,
    LoadedPlugin,
    MessageDelivery,
    PluginHost,
    QueuedInput,
    SessionCatalog,
    SessionEndReason,
    TaskCatalog,
)
from pydantic_ai_pax.plugins.factories import forget_file, import_file
from pydantic_ai_pax.plugins.menus import SettingsMenu
from pydantic_ai_pax.plugins.user_waits import UserWaits
from pydantic_ai_pax.runtime.peer_input import NO_MESSAGES
from pydantic_ai_pax.ui.prompt.prompt_queue import NOT_QUEUED
from pydantic_ai_pax.ui.rendering import theme
from pydantic_ai_pax.ui.rendering.status import Status
from pydantic_ai_pax.ui.terminal_osc import TerminalTitleState

if TYPE_CHECKING:
    from pydantic_ai_pax.plugins.loader import SessionPlugins

T = TypeVar('T')
_LOGGER = logging.getLogger(__name__)

# Local settings databases from before the package move, or from before plugins were declared as
# `Plugin` classes, can still name the old factories; `PluginSettings` already renamed `pydantic_clai2` paths.
MOVED_FACTORIES = {
    'pydantic_ai_harness.coder:Coder': 'pydantic_ai_pax.builtin_plugins.coder',
    'pydantic_ai_harness:Coder': 'pydantic_ai_pax.builtin_plugins.coder',
    'pydantic_ai_harness.subagents:SubAgents': 'pydantic_ai_harness.sub_agents:SubAgents',
    'pydantic_ai_pax.sessions': 'pydantic_ai_pax.runtime.sessions',
    'pydantic_ai_pax.ask_user_menu:activate': 'pydantic_ai_pax.builtin_plugins.ask_user_menu',
    'pydantic_ai_pax.builtin_plugins.ask_user_menu:activate': 'pydantic_ai_pax.builtin_plugins.ask_user_menu',
    'pydantic_ai_pax.builtin_plugins.browser': 'pydantic_ai_pax.builtin_plugins.cdp_browser',
    **{
        f'pydantic_ai_pax.{name}': f'pydantic_ai_pax.builtin_plugins.{name}'
        for name in (
            'repo_context',
            'compaction',
            'logfire',
            'notifications',
            'github',
            'pylon',
            'google_workspace',
            'day_ai',
            'ordinal',
            'notion',
            'slack',
            'logfire_mcp',
            'posthog',
            'grain',
            'linear',
        )
    },
}
# Moved factories whose replacement has broader capabilities (e.g. Playwright `browser` -> session-long CDP `browser`
# with workspace uploads in `full` mode), so an upgraded declaration starts disabled until the user enables it.
_DISABLE_ON_FACTORY_UPGRADE = frozenset({'pydantic_ai_pax.builtin_plugins.browser'})
RETIRED_BUILTINS: dict[str, PluginSettings] = {
    'google_workspace': PluginSettings(
        id='google_workspace', factory='pydantic_ai_harness.google_workspace:GoogleWorkspace', enabled=False
    ),
    'ordinal': PluginSettings(id='ordinal', factory='pydantic_ai_harness.ordinal:Ordinal', enabled=False),
    'slack': PluginSettings(id='slack', factory='pydantic_ai_harness.slack:Slack', enabled=False),
    'grain': PluginSettings(id='grain', factory='pydantic_ai_harness.grain:Grain', enabled=False),
}
"""Former built-in declarations. A stored copy of one loads the built-in now declared under its id."""
APPROVED_AS_WRITTEN = frozenset({HOOKS_FACTORY})
"""Factories whose project declaration is itself what runs, so an approval covers that declaration exactly.

A saved approval (same id and factory) that differs from the project's current declaration, or whose
`project_files` no longer have the contents approved, is stale: the project's, switched off, takes its
place until `/plugins enable` approves it again. Other project plugins keep a changed approval,
since their settings are the user's to edit.
"""


def same_plugin(declaration: PluginSettings, shipped: PluginSettings | None) -> bool:
    """Whether `declaration` is `shipped` itself, or the store's enabled or disabled copy of it."""
    if shipped is None:
        return False
    return declaration.model_copy(update={'enabled': True}) == shipped.model_copy(update={'enabled': True})


@dataclass(kw_only=True)
class DeclaredPlugin:
    """One declared plugin with its path and origin, without loading it."""

    declaration: PluginSettings
    path: Path | None
    builtin: bool = False
    project: bool = False

    @property
    def name(self) -> str:
        """The plugin id used by `/plugins` commands."""
        return self.declaration.id

    @property
    def source(self) -> str:
        """The file path for drop-in plugins, otherwise the import string."""
        if self.path is not None:
            return str(self.path)
        if self.project:
            return f'{self.declaration.factory} (project)'
        return f'{self.declaration.factory} (built-in)' if self.builtin else self.declaration.factory


class PromptInputs(Protocol):
    """A session's prompt as `LiveRuntime` reaches it: the inputs waiting for its turn, and the turn to steer."""

    @property
    def queue(self) -> list[QueuedInput]: ...

    def edit_queued(self, input_id: str, text: str) -> None: ...

    def remove_queued(self, input_id: str) -> None: ...

    def steer(self, text: str) -> bool: ...

    def send_message(self, text: str, *, sender: str, steer: bool) -> MessageDelivery: ...

    @property
    def handling(self) -> bool:
        """Whether the prompt handles an input now: a turn, a command, or a rewind."""
        ...


class LiveRuntime:
    """A live session as `PluginHost.live` lists it, read through the host its session plugins get."""

    def __init__(
        self,
        *,
        live_id: str,
        host: PluginHost[None],
        running: Callable[[], bool] = lambda: False,
        queued: Callable[[], int] = lambda: 0,
        changed: Callable[[], None] = lambda: None,
        inputs: Callable[[], PromptInputs | None] = lambda: None,
        forks: Callable[[], tuple[ForkInfo, ...]] = tuple,
        idle: Callable[[], bool] | None = None,
        consoles: Callable[[], Iterable[Console]] = tuple,
        title_state: Callable[[], TerminalTitleState | None] = lambda: None,
    ) -> None:
        """`host` carries the session's context; `running` says whether a turn runs in it, and `forks` lists its forks.

        `changed` tells the process's `LiveSessions` that its state may have changed. `inputs` is the session's
        prompt, which holds the input waiting for its turn and steers that turn; `None` holds none and steers nothing.
        `queued` counts the waiting input when `inputs` returns `None`; otherwise the count is the prompt's own
        queue length. `idle` is the session's full idle check; without it, the session is idle when not `busy`.
        """
        self._id = live_id
        self._host = host
        self._running = running
        self._queued = queued
        self._inputs = inputs
        self._forks = forks
        self._idle = idle
        self._consoles = consoles
        self._title_state = title_state
        self._changed = changed
        self._watchers = 0
        self._listeners: list[Callable[[], None]] = []
        self._user_waits = UserWaits(changed=self.changed)

    def is_session_console(self, console: Console) -> bool:
        """Whether `console` belongs to any live session in this process."""
        return any(existing is console for existing in self._consoles())

    @property
    def title_state(self) -> TerminalTitleState | None:
        """Shared OSC 0 title-stack state of the terminal showing this session, or `None` when none shows it."""
        return self._title_state()

    @property
    def id(self) -> str:
        """Stable while the session is live."""
        return self._id

    @property
    def host(self) -> PluginHost[None]:
        """The session's own host, carrying its console and screen."""
        return self._host

    @property
    def session_id(self) -> str | None:
        """The session's current saved conversation ID."""
        return self._host.session_id

    @property
    def directory(self) -> Path:
        """The directory the session works in."""
        return self._host.directory

    @property
    def conversation(self) -> Conversation:
        """The session's retained history."""
        return self._host.conversation

    @property
    def status(self) -> Status:
        """The session's status row."""
        return self._host.status

    @property
    def sessions(self) -> SessionCatalog | None:
        """The saved conversations."""
        return self._host.sessions

    @property
    def tasks(self) -> TaskCatalog | None:
        """The session's delegated tasks."""
        return self._host.tasks

    @property
    def forks(self) -> tuple[ForkInfo, ...]:
        """The session's background `/fork` runs, oldest first."""
        return self._forks()

    @property
    def running(self) -> bool:
        """Whether a turn runs in the session now."""
        return self._running()

    @property
    def busy(self) -> bool:
        """Whether the session handles input now or has input queued."""
        inputs = self._inputs()
        return self.running or self.queued > 0 or (inputs is not None and inputs.handling)

    @property
    def idle(self) -> bool:
        """Whether nothing runs or waits in the session, background `/fork` runs included.

        Delegated tasks count only when the session gave an `idle` check, as Pax's sessions do.
        """
        return not self.busy and not self.forks if self._idle is None else self._idle()

    @property
    def waiting_for(self) -> str | None:
        """The most recent active user wait, or `None`."""
        return self._user_waits.current

    def wait_for_user(self, reason: str, /) -> Callable[[], None]:
        """Report a nonempty reason until the returned idempotent function ends the wait."""
        return self._user_waits.start(reason)

    def setting(self, key: str, /) -> JsonValue:
        """The effective value of a Pax setting in the session."""
        return self._host.setting(key)

    def command_menu(self, name: str, /) -> SettingsMenu | None:
        """The menu bare `/NAME` opens in the session, built now from the session's own commands."""
        return self._host.command_menu(name)

    @property
    def queued(self) -> int:
        """How many inputs wait for the session's running turn or command to end."""
        inputs = self._inputs()
        return self._queued() if inputs is None else len(inputs.queue)

    @property
    def queue(self) -> list[QueuedInput]:
        """The inputs waiting for the session's running turn or command to end, oldest first."""
        inputs = self._inputs()
        return [] if inputs is None else inputs.queue

    def edit_queued(self, input_id: str, text: str, /) -> None:
        """Replace a waiting input's text, keeping its place."""
        if (inputs := self._inputs()) is None:
            raise LookupError(NOT_QUEUED)
        inputs.edit_queued(input_id, text)

    def remove_queued(self, input_id: str, /) -> None:
        """Drop a waiting input."""
        if (inputs := self._inputs()) is None:
            raise LookupError(NOT_QUEUED)
        inputs.remove_queued(input_id)

    def steer(self, text: str, /) -> bool:
        """Send `text` to the running turn now; `False` when nothing takes it."""
        inputs = self._inputs()
        return inputs is not None and inputs.steer(text)

    def send_message(self, text: str, /, *, sender: str, steer: bool = False) -> MessageDelivery:
        """Deliver `text` from the peer `sender` as its words, never as typed input."""
        if (inputs := self._inputs()) is None:
            raise RuntimeError(NO_MESSAGES)
        return inputs.send_message(text, sender=sender, steer=steer)

    @property
    def watchers(self) -> int:
        """How many `watch` calls have not stopped watching yet."""
        return self._watchers

    def watch(self) -> Callable[[], None]:
        """Count a watcher, such as a browser showing the session, until the returned function is called."""
        self._watchers += 1
        self.changed()
        watching = True

        def unwatch() -> None:
            nonlocal watching
            if watching:
                watching = False
                self._watchers -= 1
                self.changed()

        return unwatch

    def changed(self) -> None:
        """Tell this session's listeners, then those of the process's live sessions, that its state may have changed."""
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:
                # Called inside a run, a sign-in, or a command, which a plugin's listener must not end.
                _LOGGER.exception('A live session listener failed')
        self._changed()

    def listen(self, listener: Callable[[], None]) -> Callable[[], None]:
        """Call `listener` whenever `changed` is called, until the returned function is called."""
        self._listeners.append(listener)

        def unlisten() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unlisten

    def send_input(self, text: str, /, *, images: Sequence[BinaryContent] = ()) -> None:
        """Enter `text` at the session's prompt, with `images` attached."""
        self._host.send_input(text, images=images)

    def interrupt(self) -> bool:
        """Cancel the session's running turn or command."""
        return self._host.interrupt()

    async def complete(self, text: str, /) -> list[Completion]:
        """What Tab offers at the session's prompt for `text`."""
        return await self._host.complete(text)


_CURRENT: ContextVar[LiveRuntime | None] = ContextVar('pax_live_session', default=None)
"""The session whose moment, command, or run is being handled, for `LiveSessions.current`."""


def handled_session() -> LiveRuntime | None:
    """The session whose moment, command, or run is being handled now; `None` outside one."""
    return _CURRENT.get()


@contextmanager
def handling(session: LiveRuntime) -> Generator[None]:
    """Name `session` as the one being handled for the block."""
    token = _CURRENT.set(session)
    try:
        yield
    finally:
        _CURRENT.reset(token)


class JoinedSessions:
    """`LiveSessions` over a list of sessions, by default those joined to one `ProcessPlugins`.

    It opens and closes none: a `PaxProcess` replaces it with its `LiveRuntimes`, which do.
    """

    def __init__(self, sessions: Callable[[], list[LiveRuntime]]) -> None:
        self._sessions = sessions
        self._listeners: list[Callable[[], None]] = []

    def listing(self) -> list[LiveSession]:
        return list(self._sessions())

    def get(self, live_id: str, /) -> LiveSession:
        found = next((session for session in self._sessions() if session.id == live_id), None)
        if found is None:
            raise LookupError(f'No live session {live_id}')
        return found

    def current(self) -> LiveSession | None:
        current = _CURRENT.get()
        return current if any(session is current for session in self._sessions()) else None

    async def open(self, conversation_id: str, /) -> LiveSession:
        raise RuntimeError(_OPENS_NONE)

    async def new(self, *, directory: Path | None = None) -> LiveSession:
        raise RuntimeError(_OPENS_NONE)

    async def close(self, live_id: str, /) -> None:
        raise RuntimeError(_OPENS_NONE)

    def subscribe(self, listener: Callable[[], None]) -> Callable[[], None]:
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def changed(self, session: LiveRuntime) -> None:
        """Call every listener: `session`, or the listing, may have changed. A failing listener is logged."""
        for listener in list(self._listeners):
            try:
                listener()
            except Exception:
                # Called from a session's own loop, which a plugin's listener must not end.
                _LOGGER.exception('A live sessions listener failed')


_OPENS_NONE = 'This Pax opens no other live sessions.'


@dataclass
class HostBinding(Generic[DepsT]):
    """The session a process-scoped plugin's host acts for outside a handled one; `leave` and `claim` move it."""

    session: 'SessionPlugins[DepsT]'
    holding: bool = True


class ProcessPlugins(Generic[DepsT]):
    """What every live session's plugins share: declarations, the change lock, imports, and process-scoped plugins.

    The `PluginCatalog` behind `host.plugins` stays per session (`SessionPlugins`), since what is loaded,
    included, or failed can differ between sessions; its changes come through `change` and `follow`.
    """

    def __init__(
        self,
        *,
        store: SettingsStore,
        builtin: Sequence[PluginSettings] = (),
        only: Collection[str] | None = None,
        launch: Iterable[str] = (),
    ) -> None:
        """`builtin` ships with Pax; the store overrides it, as it does each session's project declarations.

        `only` names the plugins this launch loads (`pax --minimal`); the others count as disabled until the
        process ends, and nothing is saved for them. `launch` names plugins every session loads at start even
        when disabled, as `pax -x NAME` asks for; `only` never holds them off.
        """
        self.store = store
        self.builtin = canonical_plugin_declarations(builtin)
        self.only: set[str] | None = None if only is None else {canonical_plugin_id(name) for name in only}
        """The plugins this launch may load, or `None` for every enabled one; `allow` adds one enabled meanwhile."""
        self.launch: frozenset[str] = frozenset(canonical_plugin_id(name) for name in launch)
        """Plugins loaded at start for this launch only, enabled or not; nothing saved says they are enabled."""
        self.staged: dict[str, PluginSettings] = {}
        """A `/plugins add` declaration being tried before it is saved, so rejected settings never reach the store."""
        self.editing: set[str] = set()
        """Plugins whose settings menu is open, in the terminal or for an edit from elsewhere, so one edits at a time."""
        self.changing = Lock()
        """Held by each `PluginCatalog` change and `remove`, which the panel and the terminal can run at once."""
        self._sessions: list[SessionPlugins[DepsT]] = []
        self._loading: dict[str, Lock] = {}
        self._shared: dict[str, LoadedPlugin[DepsT]] = {}
        # The session each process-scoped plugin's host acts for outside a handled one: the loading session,
        # then, once that one leaves, the oldest live session that holds the plugin, else a detached stand-in.
        self._bound: dict[str, HostBinding[DepsT]] = {}
        self._agent_skips: set[str] = set()
        # A process-scoped plugin unloaded while turns run ends after the last of them: its name, the plugin, its
        # host binding, and its pending turns, by `id`. Holding the plugin keeps its `id` from being reused meanwhile.
        self._ending: dict[int, tuple[str, LoadedPlugin[DepsT], HostBinding[DepsT], int]] = {}
        # Each loaded plugin's module, by the plugin's `id`: a drop-in's leaves `sys.modules` once the plugin ends.
        self._modules: dict[int, tuple[LoadedPlugin[DepsT], ModuleType]] = {}
        self.live: JoinedSessions = JoinedSessions(lambda: [session.live_session for session in self._sessions])
        """The live sessions, as process-scoped plugins see them through `host.live`; `PaxProcess` sets its own."""

    @property
    def plugins_dir(self) -> Path:
        """Folder scanned for drop-in plugin files."""
        return self.store.plugins_dir

    def declared(self, project: Mapping[str, PluginSettings], *, console: Console) -> dict[str, PluginSettings]:
        """Every declaration a session with `project` sees: saved, staged, drop-in, project, then built-in."""
        folder = self._discover(console)
        declared = {declaration.id: self.upgrade(declaration) for declaration in self.store.plugins()}
        declared.update(self.staged)
        for name in folder.keys() - declared.keys():
            declared[name] = PluginSettings(id=name, factory=name, path=str(folder[name]))
        for name, pinned in project.items():
            # Only an approval of this factory goes stale; a drop-in or the user's own plugin under the id stays.
            approval = declared.get(name)
            if approval is None or approval.factory != pinned.factory or pinned.factory not in APPROVED_AS_WRITTEN:
                continue
            if name not in self.staged and not (
                same_plugin(approval, pinned) and self.contents_approved(name, approval)
            ):
                declared[name] = pinned
        for shipped in (project, self.builtin):
            for name in shipped.keys() - declared.keys():
                declared[name] = shipped[name]
        return self._held_off(declared)

    def _held_off(self, declared: dict[str, PluginSettings]) -> dict[str, PluginSettings]:
        """`declared`, with what a launch limited to `only` and `launch` leaves off as disabled: a copy, never saved."""
        if self.only is None:
            return declared
        # `pax --minimal -x NAME` is minimal plus NAME. Passed through as is, `-x` still skips the project's own.
        allowed = self.only | self.staged.keys() | self.launch
        return {
            name: declaration
            if name in allowed or not declaration.enabled
            else declaration.model_copy(update={'enabled': False})
            for name, declaration in declared.items()
        }

    def allow(self, name: str) -> None:
        """Let a launch limited to `only` load `name` too, once the user enables or adds it."""
        if self.only is not None:
            self.only.add(name)

    def disallow(self, name: str) -> None:
        """Take `name` out of a launch limited to `only`, once `/plugins remove` removes it for good."""
        if self.only is not None:
            self.only.discard(name)

    def note_agent_skip(self, name: str) -> bool:
        """Record that `name` was skipped because the agent already provides it; `True` only the first time."""
        if name in self._agent_skips:
            return False
        self._agent_skips.add(name)
        return True

    def declared_entries(self, project: Mapping[str, PluginSettings], *, console: Console) -> list[DeclaredPlugin]:
        """Every declaration a session with `project` sees, sorted by name, with its path and origin."""
        declared = self.declared(project, console=console)
        return [
            DeclaredPlugin(
                declaration=declaration,
                path=Path(declaration.path) if declaration.path is not None else None,
                builtin=same_plugin(declaration, self.builtin.get(name)),
                project=same_plugin(declaration, project.get(name)),
            )
            for name, declaration in sorted(declared.items())
        ]

    def check_launch(self, project: Mapping[str, PluginSettings], *, console: Console) -> None:
        """Fail on a `launch` or `only` name that no declaration a session with `project` sees has, listing them.

        A declaration the project pins also fails for `launch`: only `/plugins enable` approves one, so `launch`
        never loads it. `only` may name one, which still waits for that approval.
        """
        declared = self.declared(project, console=console)
        pinned = {name for name in self.launch & project.keys() if declared.get(name) is project[name]}
        if pinned:
            names = ', '.join(sorted(pinned))
            raise ValueError(f'{names}: declared by the project; approve it with /plugins enable first')
        available = sorted(name for name in declared if declared[name] is not project.get(name))
        unknown = (self.launch - set(available)) | ((self.only or set()) - declared.keys())
        if unknown:
            raise ValueError(f'Unknown plugin {", ".join(sorted(unknown))}; available: {", ".join(available)}')

    def upgrade(self, saved: PluginSettings) -> PluginSettings:
        """Resolve moved plugin paths and retired harness built-ins in stored declarations.

        Preserve custom settings when a local database uses an old Pax module path. Factories in
        `_DISABLE_ON_FACTORY_UPGRADE` start disabled so the user re-enables the replacement knowingly.
        """
        old = saved
        factory = MOVED_FACTORIES.get(saved.factory)
        if factory is not None:
            update: dict[str, object] = {'factory': factory}
            if old.factory in _DISABLE_ON_FACTORY_UPGRADE:
                update['enabled'] = False
                if 'chromium_sandbox' in saved.settings:
                    migrated = {key: value for key, value in saved.settings.items() if key != 'chromium_sandbox'}
                    migrated.setdefault('chrome_sandbox', saved.settings['chromium_sandbox'])
                    update['settings'] = migrated
            saved = saved.model_copy(update=update)
        current = self.builtin.get(saved.id)
        if current is not None and same_plugin(old, RETIRED_BUILTINS.get(saved.id)):
            return current.model_copy(update={'enabled': saved.enabled})
        return saved

    def stored(self, name: str) -> PluginSettings | None:
        """The stored declaration as it is now: another Pax process may have replaced it."""
        return next((saved for saved in self.store.plugins() if saved.id == name), None)

    def ensure_plugins_dir(self, console: Console) -> None:
        """Create the drop-in folder, so installing a plugin is one copy into a folder that already exists."""
        try:
            self.store.plugins_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            console.print(f'Cannot create the plugins folder: {exc}', style=theme.color(theme.ERROR), markup=False)

    def _discover(self, console: Console) -> dict[str, Path]:
        folder = self.store.plugins_dir
        if not folder.is_dir():
            return {}
        found: dict[str, Path] = {}
        try:
            children = sorted(folder.iterdir())
        except OSError as exc:
            console.print(f'Cannot discover plugins: {exc}', style=theme.color(theme.ERROR), markup=False)
            return {}
        for child in children:
            name = child.stem if child.suffix == '.py' else child.name
            if not name.isidentifier() or name.startswith('_'):
                continue
            name = canonical_plugin_id(name)
            if child.is_file() and child.suffix == '.py':
                found[name] = child
            elif (child / '__init__.py').is_file():
                found[name] = child / '__init__.py'
        return found

    def project_files(self, name: str, declaration: PluginSettings, workspace: Path | None = None) -> list[Path]:
        """The repository files an approval of `declaration` runs, whose contents `/plugins enable` approves.

        The files a project's `hooks` table runs (`HooksSettings.project_files`, from `workspace` too), and a file
        plugin's own file unless it is in the plugins folder or the built-in declaration names it. Modules that file
        imports are not among them.
        """
        if declaration.factory == HOOKS_FACTORY:
            return HooksSettings.model_validate(declaration.settings).project_files(workspace)
        shipped = self.builtin.get(name)
        if declaration.path is None or (shipped is not None and shipped.path == declaration.path):
            return []
        path = Path(declaration.path)
        # `..` collapsed first: a path that only passes through the plugins folder names a file outside it. The
        # folder counts resolved too, as Git installs are saved there; the path is not, so a symlinked drop-in stays.
        folders = (self.plugins_dir, self.plugins_dir.resolve())
        inside = any(Path(os.path.normpath(path)).is_relative_to(os.path.normpath(folder)) for folder in folders)
        return [] if inside else [path]

    def contents_approved(self, name: str, declaration: PluginSettings) -> bool:
        """Whether each of the declaration's `project_files` still has the contents `/plugins enable` approved."""
        files = self.project_files(name, declaration)
        scope = _scope(declaration)
        return all(self.store.approved_sha256(path, scope) == file_sha256(path) for path in files)

    def approve(self, name: str, declaration: PluginSettings, workspace: Path | None = None) -> None:
        """Approve the contents the declaration's `project_files` have now; none, if one of them cannot be read."""
        digests = {path: file_sha256(path) for path in self.project_files(name, declaration, workspace)}
        if unreadable := [str(path) for path, digest in digests.items() if not digest]:
            raise ValueError(f'Cannot approve {name}: {", ".join(unreadable)} is missing or not a file Pax can read.')
        if digests:
            self.store.approve_files(digests, _scope(declaration))

    def import_module(self, name: str, declaration: PluginSettings, *, fresh: bool) -> ModuleType:
        """The declaration's module: a drop-in file afresh, else the installed module, reloaded when `fresh`.

        A project file runs only with the contents `/plugins enable` approved: its bytes are read once, so the
        ones checked are the ones run.
        """
        if declaration.path is not None:
            path = Path(declaration.path)
            if not path.is_absolute():
                # Saved approvals are shared by every repository, so a relative path would run whatever
                # file sits at it under the launch directory. Project files are anchored before approval.
                raise ValueError(
                    f'{path} is relative, so it would load from whichever directory Pax starts in. '
                    f'Use /plugins remove {name} and approve it again, or give it an absolute path.'
                )
            if not self.project_files(name, declaration):
                return import_file(name, path)
            source = read_regular_file(path)
            if self.store.approved_sha256(path) != hashlib.sha256(source).hexdigest():
                raise ValueError(
                    f'{path} is not as you approved it. Review it, then run /plugins enable {name} '
                    'to approve it as it is now.'
                )
            return import_file(name, path, source)
        module = importlib.import_module(declaration.factory.partition(':')[0])
        return importlib.reload(module) if fresh else module

    def built_from(self, loaded: LoadedPlugin[DepsT], module: ModuleType) -> None:
        """Note the `module` that `loaded` was built from, which `release` forgets once it ends if a drop-in."""
        self._modules[id(loaded)] = (loaded, module)

    def rebuilt(self, old: LoadedPlugin[DepsT], new: LoadedPlugin[DepsT]) -> None:
        """Move the module `built_from` noted for `old` to `new`, which replaces it with fresh capabilities."""
        if (noted := self._modules.pop(id(old), None)) is not None:
            self._modules[id(new)] = (new, noted[1])

    def release(self, loaded: LoadedPlugin[DepsT]) -> None:
        """Take the drop-in module an ended plugin was built from out of `sys.modules`."""
        forget_file(self._modules.pop(id(loaded), (loaded, None))[1])

    @property
    def sessions(self) -> tuple['SessionPlugins[DepsT]', ...]:
        """The live sessions' plugins, oldest first."""
        return tuple(self._sessions)

    def join(self, session: 'SessionPlugins[DepsT]') -> None:
        """Count `session` among the live ones, so it follows changes and gets process-scoped plugins."""
        if session not in self._sessions:
            self._sessions.append(session)
            self.live.changed(session.live_session)

    def leave(self, session: 'SessionPlugins[DepsT]') -> None:
        """Stop counting `session` among the live ones, handing the process-scoped plugin hosts bound to it on."""
        if session not in self._sessions:
            return
        self._sessions = [joined for joined in self._sessions if joined is not session]
        if self._sessions:
            for name, binding in self._bound.items():
                # A plugin still starting stays with its loading session, which finishes or drops it.
                if binding.session is session and (loaded := self._shared.get(name)) is not None:
                    self._hand_on(name, binding, loaded)
            for name, loaded, binding, _ in self._ending.values():
                if binding.session is session:
                    self._hand_on(name, binding, loaded)
        self.live.changed(session.live_session)

    def _hand_on(self, name: str, binding: HostBinding[DepsT], loaded: LoadedPlugin[DepsT]) -> None:
        """Bind `name` to the oldest live session holding it, else the oldest live one, and move its host there."""
        holder = next((joined for joined in self._sessions if joined.holds(name, loaded)), None)
        binding.session, binding.holding = holder or self._sessions[0], holder is not None
        binding.session.adopt(loaded, holding=binding.holding)

    def claim(self, name: str, session: 'SessionPlugins[DepsT]') -> None:
        """Move `name`'s host to `session`, which now holds it, if it is bound to a session that doesn't."""
        binding, loaded = self._bound.get(name), self._shared.get(name)
        if binding is not None and loaded is not None and not binding.session.holds(name, loaded):
            binding.session, binding.holding = session, True
            session.adopt(loaded, holding=True)

    @asynccontextmanager
    async def loading(self, name: str) -> AsyncGenerator[None]:
        """Held while a session loads `name`, so sessions load it one at a time and build a process plugin once."""
        lock = self._loading.setdefault(name, Lock())
        try:
            async with lock:
                yield
        finally:
            if self._loading.get(name) is lock and not lock.locked() and not lock.statistics().tasks_waiting:
                del self._loading[name]

    def bind(self, name: str, session: 'SessionPlugins[DepsT]') -> HostBinding[DepsT]:
        """Bind the process-scoped plugin `name` to `session`, which is loading it, until the plugin is dropped."""
        self._bound[name] = binding = HostBinding(session)
        return binding

    def here(self, origin: 'SessionPlugins[DepsT]') -> 'SessionPlugins[DepsT]':
        """The session being handled now, if it is live here; else `origin`, the one that loaded a plugin.

        Once `origin` has left, the oldest live session stands in for it, so a closed one never joins again.
        """
        current = _CURRENT.get()
        found = next((session for session in self._sessions if session.live_session is current), None)
        if found is not None or origin in self._sessions:
            return found if found is not None else origin
        return self._sessions[0] if self._sessions else origin

    async def change(
        self, name: str, apply: Callable[[], Awaitable[T]], *, origin: 'SessionPlugins[DepsT]', again: bool
    ) -> T:
        """Apply a change to `name` in `origin` under the change lock, then have every other live session follow it.

        They follow also when `origin` fails, since what it saved first, such as `enabled`, may load elsewhere.
        `again` loads it again where it stays loaded, as after new settings or a reload.
        """
        async with self.changing:
            return await self.followed(name, apply, origin=origin, again=again)

    async def followed(
        self, name: str, apply: Callable[[], Awaitable[T]], *, origin: 'SessionPlugins[DepsT]', again: bool
    ) -> T:
        """`change`, for a caller already holding the change lock."""
        try:
            result = await apply()
        except Exception:
            await self.follow(name, origin=origin, again=again)
            raise
        await self.follow(name, origin=origin, again=again)
        return result

    async def follow(self, name: str, *, origin: 'SessionPlugins[DepsT]', again: bool) -> None:
        """Have every live session but `origin` catch up with a change `origin` made to `name`."""
        for session in list(self._sessions):
            if session is not origin:
                await session.follow(name, again=again)

    def shared(self, name: str) -> LoadedPlugin[DepsT] | None:
        """The loaded process-scoped plugin `name`, if there is one."""
        return self._shared.get(name)

    def shared_plugins(self) -> list[tuple[str, LoadedPlugin[DepsT]]]:
        """Every loaded process-scoped plugin, in load order."""
        return list(self._shared.items())

    def register_shared(self, name: str, *, loaded: LoadedPlugin[DepsT]) -> None:
        """Record a process-scoped plugin as it starts; `forget_shared` drops it if starting fails."""
        self._shared[name] = loaded

    def forget_shared(self, name: str, *, loaded: LoadedPlugin[DepsT] | None) -> None:
        """Drop a process-scoped plugin that failed to start; no other session joined it, as `loading` held them."""
        if loaded is not None and self._shared.get(name) is loaded:
            del self._shared[name]
        if name not in self._shared:
            self._bound.pop(name, None)

    async def share(self, name: str, loaded: LoadedPlugin[DepsT], *, origin: 'SessionPlugins[DepsT]') -> None:
        """Join a process-scoped plugin `origin` just loaded to every other live session that can take it."""
        for session in list(self._sessions):
            if session is not origin:
                await session.join_shared(name, loaded)

    async def unload_shared(self, name: str, *, reason: SessionEndReason, origin: 'SessionPlugins[DepsT]') -> None:
        """Take a process-scoped plugin out of every session, and end it once every running turn is over."""
        loaded = self._shared.pop(name)
        binding = self._bound.pop(name)
        holders = [session for session in self._sessions if session.holds(name, loaded)]
        for session in holders:
            session.detach(name, loaded)
        # Only a turn that bound it, or a selection handler of it, may still use it.
        waiting = [session for session in holders if session.held]
        if not waiting:
            await origin.end(name, loaded, reason=reason)
            return
        self._ending[id(loaded)] = (name, loaded, binding, len(waiting))
        for session in waiting:
            session.retire(name, loaded, reason=reason)

    def last_end(self, loaded: LoadedPlugin[DepsT]) -> bool:
        """Whether ending `loaded` now is due: not a process-scoped plugin another running turn still holds."""
        ending = self._ending.get(id(loaded))
        if ending is None:
            return True
        if (pending := ending[3]) > 1:
            self._ending[id(loaded)] = (*ending[:3], pending - 1)
            return False
        del self._ending[id(loaded)]
        return True

    async def close(self, reason: SessionEndReason, *, origin: 'SessionPlugins[DepsT]') -> None:
        """End every process-scoped plugin, last loaded first, as the process stops; `origin` reports failures.

        Closed from inside a turn of `origin`, they end once that turn is over, as an unload would.
        """
        for name in reversed(list(self._shared)):
            loaded = self._shared.pop(name)
            del self._bound[name]
            for session in self._sessions:
                session.detach(name, loaded)
            if not origin.retire(name, loaded, reason=reason):
                await origin.end(name, loaded, reason=reason)


def _scope(declaration: PluginSettings) -> str | None:
    """The `approved_files` scope of the declaration's `project_files`: a `hooks` table's files are its own."""
    return HOOKS_FACTORY if declaration.factory == HOOKS_FACTORY else None
