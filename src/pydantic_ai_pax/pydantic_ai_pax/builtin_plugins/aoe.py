"""Opt-in Agent of Empires (AoE) status, session, and title integration.

AoE launches Pax as a custom agent in a tmux session and reads a non-built-in agent's state from
`/tmp/aoe-hooks-<euid>/<instance>/status`. This plugin writes that file the way AoE's own hooks do,
publishes the conversation ID and Pax's full idle check (`host.process_idle`) beside it, remembers which
conversation the AoE session holds so a restarted pane picks it up again, and, when its `titles`
setting is on, pushes the conversation title with `aoe session rename`.
"""

import asyncio
import logging
import math
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import anyio
from anyio.to_thread import run_sync
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pydantic_ai import AgentRunResult, RunContext
from pydantic_ai.capabilities import AbstractCapability, AgentCapability, WrapRunHandler
from pydantic_ai_pax.builtin_plugins.run_waits import RunWaits, RunWaitsCapability
from pydantic_ai_pax.paths import state_dir
from pydantic_ai_pax.plugins import (
    ConversationChanged,
    ConversationDeleted,
    Plugin,
    PluginHost,
    SessionEnd,
    SessionStart,
    TurnEnd,
)
from pydantic_ai_pax.ui.rendering.tool_output import terminal_plain_text

_LOGGER = logging.getLogger(__name__)

AoeStatus = Literal['running', 'waiting', 'idle', 'error']

_INSTANCE_ID = re.compile(r'[A-Za-z0-9_-]{1,64}')
"""AoE's `validate_instance_id`: one safe path component."""
_SESSION_ID = re.compile(r'[A-Za-z0-9_.][A-Za-z0-9_.-]{0,255}')
"""AoE's `is_valid_session_id`."""
_AGENT_SESSION = re.compile(r'aoe_(?!term_).*_([A-Za-z0-9_-]{1,8})')
"""The tmux session AoE starts an agent in: `aoe_<title>_<first 8 characters of the instance ID>`."""
_PAX_COMMANDS = frozenset({'pax', 'pydantic-ai-pax', 'clai2', 'pydantic-clai2'})
_RUNNING_REFRESH = 60.0
"""AoE ignores a `running` status older than 15 minutes, so a long run rewrites it well before that."""
_IDLE_POLL = 1.0
"""Commands, queued input, and background work send no event, so the full idle check is polled; this also
wakes the `running` refresh."""
_LOOKUP_ATTEMPTS = 20
_LOOKUP_INTERVAL = 0.25
"""AoE sets the instance ID on the tmux session just after starting the pane, so allow it five seconds."""
_COMMAND_TIMEOUT = 10.0
TITLES_FEATURE = 'aoe-titles'
"""Tags a saved `titles` setting, so a build without it ignores the setting instead of failing to load."""


class AoeSettings(BaseModel):
    """What `/plugins add aoe pydantic_ai_pax.builtin_plugins.aoe '{...}'` may override."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    titles: bool = Field(
        default=False,
        description=(
            "Rename the AoE session after the conversation title. With AoE's `session.tie_workdir_to_name`, "
            'a rename can move an AoE-managed worktree out from under Pax.'
        ),
    )


def hooks_base() -> Path:
    """The per-user directory AoE reads hook files from; `/tmp` regardless of `TMPDIR`, as AoE has it."""
    return Path(f'/tmp/aoe-hooks-{os.geteuid()}')


def state_directory() -> Path:
    """Where the AoE session to conversation mapping lives: `$XDG_STATE_HOME/pydantic-ai-pax/aoe`."""
    return state_dir() / 'aoe'


def run_command(*argv: str) -> subprocess.CompletedProcess[str] | None:
    """Run a short command; `None` when it cannot start or times out."""
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=_COMMAND_TIMEOUT, check=False)
    except (OSError, subprocess.TimeoutExpired):
        _LOGGER.debug('aoe: %s failed', argv[0], exc_info=True)
        return None


def _output(*argv: str) -> str | None:
    result = run_command(*argv)
    return result.stdout if result is not None and result.returncode == 0 else None


@dataclass(frozen=True)
class Pane:
    """The AoE instance a tmux pane belongs to, and the pane's first process."""

    instance_id: str
    pane_pid: int


def locate(pane: str) -> Pane | None:
    """The AoE instance running in tmux pane `pane`, or `None` outside an AoE agent session.

    The ID comes from this process's environment or, as AoE sets it for custom agents, the tmux
    session's hidden environment. AoE sets that just after the pane starts, so it is retried briefly.
    """
    shown = _output('tmux', 'display-message', '-p', '-t', pane, '#{session_name}\t#{pane_pid}')
    if shown is None:
        return None
    session_name, _, pane_pid = shown.strip().rpartition('\t')
    if not pane_pid.isdigit():
        return None
    instance_id = os.environ.get('AOE_INSTANCE_ID')
    if instance_id is None:
        instance_id = _hidden_instance_id(pane, session_name)
        if instance_id is None:
            return None
    return Pane(instance_id, int(pane_pid)) if _INSTANCE_ID.fullmatch(instance_id) else None


def _hidden_instance_id(pane: str, session_name: str) -> str | None:
    """The ID in the tmux session's hidden environment, when `session_name` is that instance's agent session."""
    agent_session = _AGENT_SESSION.fullmatch(session_name)
    if agent_session is None:
        return None
    instance_id = None
    for attempt in range(_LOOKUP_ATTEMPTS):
        if attempt:
            time.sleep(_LOOKUP_INTERVAL)
        hidden = _output('tmux', 'show-environment', '-t', pane, '-h', 'AOE_INSTANCE_ID')
        if hidden is not None and hidden.startswith('AOE_INSTANCE_ID='):
            instance_id = hidden.strip().partition('=')[2]
            break
    if instance_id is None or not instance_id.startswith(agent_session.group(1)):
        return None
    return instance_id


def nested(pane_pid: int) -> bool:
    """Whether another Pax is an ancestor of this process within the pane, so that one reports instead."""
    listing = _output('ps', '-A', '-o', 'pid=,ppid=,args=')
    if listing is None:
        return False
    processes: dict[int, tuple[int, str]] = {}
    for line in listing.splitlines():
        fields = line.split(None, 2)
        if len(fields) >= 2 and fields[0].isdigit() and fields[1].isdigit():
            processes[int(fields[0])] = (int(fields[1]), fields[2] if len(fields) == 3 else '')
    pid, seen = os.getpid(), set[int]()
    # `ps` on macOS and BSD lists PID 0 as its own parent, so stop at the first PID seen twice.
    while pid != pane_pid and pid in processes and pid not in seen:
        seen.add(pid)
        pid = processes[pid][0]
        if pid in processes and _is_pax(processes[pid][1]):
            return True
    return False


def _is_pax(args: str) -> bool:
    tokens = args.split()
    return any(Path(token).name in _PAX_COMMANDS for token in tokens[:2]) or tokens[1:3] in (
        ['-m', 'pydantic_ai_pax'],
        ['-m', 'pydantic_clai2'],
    )


def _file_flags() -> int:
    """Flags for a new hook file; a function, as Windows lacks `O_NOFOLLOW` and the module must import there."""
    return os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC


def _directory_flags() -> int:
    """Flags for a hook directory; a function, as Windows lacks `O_DIRECTORY` and `O_NOFOLLOW`."""
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_directory(name: str | os.PathLike[str], *, parent: int | None = None, create: bool) -> int | None:
    """Open a directory as AoE's `dir_guard` does: no symlink, owned by this user, no group or other access."""
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
        except FileExistsError:
            pass
    try:
        descriptor = os.open(name, _directory_flags(), dir_fd=parent)
    except FileNotFoundError:
        return None
    info = os.fstat(descriptor)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o7077:
        os.close(descriptor)
        raise PermissionError(f'{name} must be a directory owned by this user with mode 0700')
    return descriptor


def _write_at(directory: int, name: str, content: str, *, mode: int = 0o600) -> None:
    """Replace `name` atomically: write a fresh temporary file beside it, then rename it over."""
    temporary = f'.{name}.{secrets.token_hex(8)}.tmp'
    descriptor = os.open(temporary, _file_flags(), mode, dir_fd=directory)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
            file.write(content)
        os.rename(temporary, name, src_dir_fd=directory, dst_dir_fd=directory)
    except BaseException:
        os.unlink(temporary, dir_fd=directory)
        raise


@dataclass(frozen=True)
class HookFiles:
    """One AoE instance's hook directory, written with the guards AoE applies when reading it."""

    base: Path
    instance_id: str

    def write(self, name: str, content: str) -> None:
        """Write a file, creating the per-user and per-instance directories as AoE would."""
        base = _open_directory(self.base, create=True)
        assert base is not None, 'a directory just created exists'
        try:
            instance = _open_directory(self.instance_id, parent=base, create=True)
            assert instance is not None, 'a directory just created exists'
            try:
                _write_at(instance, name, content)
            finally:
                os.close(instance)
        finally:
            os.close(base)

    def remove(self, name: str) -> None:
        """Remove a file if its directory is still there; AoE deletes the directory when it stops a session."""
        base = _open_directory(self.base, create=False)
        if base is None:
            return
        try:
            instance = _open_directory(self.instance_id, parent=base, create=False)
            if instance is None:
                return
            try:
                os.unlink(name, dir_fd=instance)
            except FileNotFoundError:
                pass
            finally:
                os.close(instance)
        finally:
            os.close(base)


@dataclass(frozen=True)
class Mappings:
    """Which conversation each AoE instance holds, kept across restarts in 0600 files."""

    directory: Path

    def read(self, instance_id: str) -> str | None:
        """The conversation last recorded for `instance_id`."""
        try:
            saved = (self.directory / instance_id).read_text(encoding='utf-8').strip()
        except FileNotFoundError:
            return None
        return saved if _SESSION_ID.fullmatch(saved) else None

    def write(self, instance_id: str, conversation_id: str) -> None:
        """Record `conversation_id` for `instance_id`."""
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        descriptor = os.open(self.directory, _directory_flags())
        try:
            _write_at(descriptor, instance_id, conversation_id + '\n')
        finally:
            os.close(descriptor)

    def forget(self, conversation_id: str) -> None:
        """Remove each instance's record of `conversation_id`."""
        for path in self.directory.iterdir() if self.directory.is_dir() else ():
            with suppress(OSError):
                if path.read_text(encoding='utf-8').strip() == conversation_id:
                    path.unlink()


class _CurrentSession(BaseModel):
    """The part of `aoe session current --json` this plugin reads."""

    id: str
    profile: str


def aoe_profile(aoe: str, instance_id: str) -> str | None:
    """The AoE profile holding this pane's session, from `aoe session current --json`."""
    shown = _output(aoe, 'session', 'current', '--json')
    if shown is None:
        return None
    try:
        current = _CurrentSession.model_validate_json(shown)
    except ValidationError:
        return None
    return current.profile if current.id == instance_id else None


def rename(aoe: str, profile: str, instance_id: str, title: str) -> bool | None:
    """Set the AoE session title: `False` when AoE refuses, `None` when `aoe` did not run to completion."""
    # `--title=` keeps a title that starts with `-` from reading as an option.
    result = run_command(aoe, '-p', profile, 'session', 'rename', instance_id, f'--title={title}')
    if result is None:
        return None
    if result.returncode != 0:
        _LOGGER.debug('aoe: session rename failed: %s', result.stderr.strip())
    return result.returncode == 0


@dataclass(kw_only=True)
class _Published:
    status: AoeStatus | None = None
    status_at: float = -math.inf
    idle: bool | None = None
    session_id: str | None = None
    title: str | None = None


@dataclass(kw_only=True)
class _Reporter:
    """Tracks what AoE should show, and publishes it from one worker task once attached to an instance."""

    host: PluginHost[None]
    running: int = 0
    waits: RunWaits = field(init=False)
    failed: bool = False
    hooks: HookFiles | None = None
    mappings: Mappings | None = None
    aoe: str | None = None
    profile: str | None = None
    titles: bool = False
    published: _Published = field(default_factory=_Published)
    changed: anyio.Event = field(default_factory=anyio.Event)
    worker: asyncio.Task[None] | None = None

    def __post_init__(self) -> None:
        self.waits = RunWaits(on_change=self.update)

    @property
    def status(self) -> AoeStatus:
        return 'waiting' if self.waits.waiting else 'running' if self.running else 'error' if self.failed else 'idle'

    def foreground(self, ctx: RunContext[None]) -> bool:
        """A run of the shell's own conversation, rather than a background `/fork`."""
        return ctx.conversation_id == self.host.conversation.conversation_id

    def update(self) -> None:
        self.changed.set()

    async def run(self, ctx: RunContext[None], handler: WrapRunHandler) -> AgentRunResult[object]:
        foreground = self.foreground(ctx)
        self.running += foreground
        # The next prompt's run clears a failure; a `/fork` starting or finishing leaves it showing.
        self.failed = self.failed and not foreground
        self.update()
        try:
            return await handler()
        finally:
            self.running -= foreground
            self.update()

    async def attach(self, *, hooks: HookFiles, mappings: Mappings, aoe: str | None) -> None:
        self.hooks = hooks
        self.mappings = mappings
        self.aoe = aoe
        self.worker = asyncio.create_task(self.publish(), name='pax-aoe')

    async def publish(self) -> None:
        """Write whatever changed, one write at a time, until the plugin unloads."""
        while True:
            self.changed = anyio.Event()
            for step in (self.publish_idle, self.publish_status, self.publish_session, self.publish_title):
                try:
                    await step()
                except Exception:
                    _LOGGER.debug('aoe: publishing failed', exc_info=True)
            with anyio.move_on_after(_IDLE_POLL):
                await self.changed.wait()

    @property
    def instance(self) -> HookFiles:
        assert self.hooks is not None, 'only an attached reporter publishes'
        return self.hooks

    async def publish_idle(self) -> None:
        idle = self.host.process_idle
        if idle != self.published.idle:
            await run_sync(self.instance.write, 'idle', 'true' if idle else 'false')
            self.published.idle = idle

    async def publish_status(self) -> None:
        published, status = self.published, self.status
        stale = time.monotonic() - published.status_at >= _RUNNING_REFRESH
        if status != published.status or (status == 'running' and stale):
            await run_sync(self.instance.write, 'status', status)
            published.status, published.status_at = status, time.monotonic()

    async def publish_session(self) -> None:
        conversation_id = self.host.conversation.conversation_id
        if conversation_id == self.published.session_id:
            return
        assert self.mappings is not None, 'only an attached reporter publishes'
        # The mapping first: it lives outside the hooks directory, so it lands even when that is unusable.
        await run_sync(self.mappings.write, self.instance.instance_id, conversation_id)
        if _SESSION_ID.fullmatch(conversation_id):
            await run_sync(self.instance.write, 'session_id', conversation_id + '\n')
        # Only now, so a failed write is tried again on the next change.
        self.published.session_id = conversation_id

    async def publish_title(self) -> None:
        title = self.host.conversation.title
        if not self.titles or self.aoe is None or title is None or title == self.published.title:
            return
        instance_id = self.instance.instance_id
        # Whatever happens, try again only for the next title, not on every status change.
        self.published.title = title
        if self.profile is None:
            self.profile = await run_sync(aoe_profile, self.aoe, instance_id)
        if self.profile is not None and await run_sync(rename, self.aoe, self.profile, instance_id, title) is False:
            # AoE refused, as it does for a running worktree-tied session, so stop asking for this session.
            self.titles = False

    def turn_failed(self) -> None:
        """A turn failed, before or during its run: `error` lasts until the next prompt's run starts."""
        self.failed = True
        self.update()

    async def stop(self) -> None:
        with anyio.CancelScope(shield=True):
            if self.worker is not None:
                self.worker.cancel()
                try:
                    await self.worker
                except asyncio.CancelledError:
                    pass
            if self.hooks is not None:
                for name in ('status', 'idle'):
                    try:
                        await run_sync(self.hooks.remove, name)
                    except OSError:
                        _LOGGER.debug('aoe: could not remove %s', name, exc_info=True)


@dataclass
class _Reporting(AbstractCapability[None]):
    """Report foreground runs as they happen."""

    reporter: _Reporter

    async def wrap_run(self, ctx: RunContext[None], *, handler: WrapRunHandler) -> AgentRunResult[object]:
        return await self.reporter.run(ctx, handler)


class AoePlugin(Plugin[AoeSettings]):
    """Report to Agent of Empires only inside its tmux sessions. Nothing happens anywhere else."""

    shapes_context = False

    requires = {'titles': [TITLES_FEATURE]}

    def __init__(self, host: PluginHost[None], settings: AoeSettings) -> None:
        super().__init__(host, settings)
        self.pane = os.environ.get('TMUX_PANE')
        # Headless runs have no terminal, and AoE only starts Pax in a tmux pane on a POSIX system.
        candidate = sys.platform != 'win32' and bool(os.environ.get('TMUX')) and bool(self.pane)
        self.reporter = _Reporter(host=host) if candidate and host.console.is_terminal else None
        if self.reporter is not None:
            self.reporter.titles = settings.titles

    def get_capabilities(self) -> Sequence[AgentCapability[None]]:
        return () if self.reporter is None else (self._waits, self._reporting)

    def _waits(self, ctx: RunContext[None]) -> RunWaitsCapability | None:
        # Per run, as `on_session_start` drops the reporter outside an AoE session.
        return None if self.reporter is None else RunWaitsCapability(self.reporter.waits)

    def _reporting(self, ctx: RunContext[None]) -> _Reporting | None:
        return None if self.reporter is None else _Reporting(self.reporter)

    async def on_session_start(self, event: SessionStart) -> None:
        reporter, pane = self.reporter, self.pane
        if reporter is None or pane is None:
            return
        try:
            located = await run_sync(locate, pane, abandon_on_cancel=True)
            if located is None or await run_sync(nested, located.pane_pid, abandon_on_cancel=True):
                self.reporter = None
                return
            mappings = Mappings(state_directory())
            if not event.conversation_chosen:
                await self._restore(await run_sync(mappings.read, located.instance_id))
            await reporter.attach(
                hooks=HookFiles(hooks_base(), located.instance_id),
                mappings=mappings,
                aoe=await run_sync(shutil.which, 'aoe'),
            )
        except Exception:
            _LOGGER.debug('aoe: could not attach to the AoE session', exc_info=True)

    async def _restore(self, conversation_id: str | None) -> None:
        """Pick up the conversation a restarted pane held, unless this one already has history.

        The AoE session is what holds the conversation, so it is resumed even when the pane now runs in
        another directory than it was saved in, as after AoE renamed or moved its worktree.
        Its history shows through the renderers loaded so far, not those of plugins registered after this one.
        """
        conversation = self.host.conversation
        if conversation_id is None or conversation.messages or conversation.title is not None:
            return
        try:
            notice = await conversation.resume(conversation_id, allow_other_directory=True)
        except (LookupError, ValueError, RuntimeError) as exc:
            _LOGGER.debug('aoe: could not resume %s', conversation_id, exc_info=True)
            notice = f'Could not resume conversation {conversation_id} of this AoE session: {exc}'
        self.host.console.print(terminal_plain_text(notice), markup=False)

    async def on_turn_end(self, event: TurnEnd) -> None:
        # Only a failure changes anything: a fork finishing must not clear another turn's `error`.
        if self.reporter is not None and event.outcome == 'failed':
            self.reporter.turn_failed()

    async def on_conversation_changed(self, event: ConversationChanged) -> None:
        if self.reporter is not None:
            self.reporter.update()

    async def on_conversation_deleted(self, event: ConversationDeleted) -> None:
        # A reused ID is in use again, so a mapping to it is current.
        if event.reason == 'deleted':
            await run_sync(Mappings(state_directory()).forget, event.conversation_id)

    async def on_session_end(self, event: SessionEnd) -> None:
        # Failed loads also call this, so it must tolerate a session that never started.
        if self.reporter is not None:
            await self.reporter.stop()
