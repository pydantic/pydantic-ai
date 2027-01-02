"""Keep the `run_code` REPL across agent runs in a store the host provides."""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Generic, Protocol

import anyio
from anyio.to_thread import run_sync
from pydantic import TypeAdapter, ValidationError
from pydantic_monty import MontyError, ResourceLimits

from pydantic_ai import RunContext
from pydantic_ai.tools import AgentDepsT
from pydantic_ai_harness._monty_exec import MontyRunState, call_monty
from pydantic_ai_harness._private_dir import check_private_dir

_logger = logging.getLogger(__name__)

_STATE_HEADER = b'pydantic-ai-harness code-mode REPL v2\n'
"""Starts every saved state, ahead of the JSON `resource_limits` line, the JSON file record line and the Monty dump."""

_V1_STATE_HEADER = b'pydantic-ai-harness code-mode REPL v1\n'
"""Starts a state saved before the file record was kept: the JSON `resource_limits` line and the Monty dump.

It restores with an empty record, so a file it holds reaches the model as the data it is.
"""

_FILE_RECORD = TypeAdapter(list[str])
"""The file record line of a saved state: the digests of the files tool results handed the REPL."""

SAVE_TIMEOUT_SECONDS = 10.0
"""How long the end of a run waits for the REPL dump and `CodeModeReplStore.save`.

The save is shielded so a cancelled run still keeps its REPL, and this bounds how long that
shield can hold up the cancellation, for a remote worker or a store that stops responding.
"""


class CodeModeReplStore(Protocol[AgentDepsT]):
    """Where `CodeMode` keeps the `run_code` REPL between agent runs.

    Each agent run starts its own REPL. With a store, a run that calls `run_code` first loads the
    state saved for it, and saves the REPL again when the run ends, so variables, imports, and
    function definitions carry over to the next run. Key the state by what identifies the
    conversation, usually `ctx.conversation_id`.

    The state is opaque: Monty's dump of the REPL, behind a header recording the `resource_limits`
    it was saved under, since a restored REPL keeps the limits of the session it came from, and the
    files tool results handed it, which a snippet in a later run can still return as files. A state
    saved under other limits is dropped and the run starts fresh. Its size grows with the values the
    REPL holds; a store that limits it can drop an oversized state and forget the old one.

    Monty does not authenticate a dump, so return only states this application saved, from storage
    no one else can write to.

    A store error does not fail the run: a failed `load` starts a fresh REPL, and a failed `save`
    leaves what the store held before. A run whose `load` failed does not save, so the state it
    could not read is still there for the next run, unless it restarted the REPL with `restart: true`.
    A `save` still running after `SAVE_TIMEOUT_SECONDS` is cancelled; work it handed to a thread may
    still finish, so write atomically. Each is logged as a warning.
    """

    async def load(self, ctx: RunContext[AgentDepsT]) -> bytes | None:
        """Return the state saved for this run, or `None` to start a fresh REPL."""
        ...

    async def save(self, ctx: RunContext[AgentDepsT], state: bytes | None) -> None:
        """Keep `state` for the next run; `None` means `restart: true` cleared the REPL, so forget it."""
        ...


_FILE_NAME_ID = re.compile(r'[0-9a-z_-]+')
"""Conversation IDs a `FileReplStore` keeps: safe as file names, and lowercase so a case-insensitive file
system cannot merge two of them."""


@dataclass(frozen=True)
class FileReplStore:
    """A `CodeModeReplStore` that keeps each conversation's REPL in its own file in `directory`.

    The file is named after `ctx.conversation_id`. A conversation whose ID is not lowercase letters,
    digits, `-` and `_` keeps its REPL to the run. Every save replaces the file atomically, owner-only.
    A missing file starts a fresh REPL. One that can't be read or is refused makes `load` raise, so `CodeMode`
    logs it and starts fresh without saving over it. Other file errors are logged as warnings, not raised.

    A run given no `conversation_id` and no history gets a new UUID from the agent, which names a file
    too, so each such one-shot run that calls `run_code` leaves a file of up to `max_bytes` behind. The
    store removes nothing on its own: `delete` a conversation you are done with, or subclass and skip
    saving for runs you don't continue. Use `copy` when you fork a conversation.
    """

    directory: str | Path
    """Where the states are kept, created owner-only on the first save.

    Monty does not authenticate a saved state, so the directory is the only check on who wrote it: one that
    is a symbolic link or that another user owns is refused, with a warning: nothing in it is read, written,
    copied or removed, and the run starts fresh. One that others can read or write is made owner-only.
    """
    max_bytes: int = field(default=32 * 1024 * 1024, kw_only=True)
    """A larger state is not saved, and the conversation's previous one is removed, so a REPL holding a
    runaway value does not fill the disk. The default is 32 MiB."""
    _deletions: dict[str, int] = field(default_factory=dict[str, int], init=False, repr=False, compare=False)
    """How often each ID was deleted, so a write already abandoned to its thread cannot bring a deleted REPL back."""

    def path(self, conversation_id: str) -> Path | None:
        """Where `conversation_id`'s REPL is kept, or `None` when its ID cannot name a file."""
        return Path(self.directory) / f'{conversation_id}.bin' if _FILE_NAME_ID.fullmatch(conversation_id) else None

    async def load(self, ctx: RunContext[object]) -> bytes | None:
        """The REPL saved for this conversation, or `None` when there is none.

        A file that can't be read or is refused raises `OSError` rather than returning `None`, so the run
        that could not read it does not replace it.
        """
        path = self._run_path(ctx)
        if path is None:
            return None
        try:
            return await run_sync(_read_private, path, abandon_on_cancel=True)
        except FileNotFoundError:
            return None

    async def save(self, ctx: RunContext[object], state: bytes | None) -> None:
        """Replace this conversation's REPL, or forget it when `state` is `None` or over `max_bytes`."""
        path = self._run_path(ctx)
        if path is None:
            return
        if state is not None and len(state) > self.max_bytes:
            _logger.warning('Not saving the REPL state: %d bytes is over the %d byte limit', len(state), self.max_bytes)
            state = None
        try:
            if state is None:
                await run_sync(_unlink, path, abandon_on_cancel=True)
            else:
                # Abandoned rather than awaited when `CodeMode` gives up on the save; the write is atomic.
                deletions = self._deletions.get(path.stem, 0)
                await run_sync(self._write_unless_deleted, path, state, deletions, abandon_on_cancel=True)
        except OSError as exc:
            _logger.warning('Could not save the REPL state %s: %s', path, exc)

    async def copy(self, *, source: str, target: str) -> None:
        """Give conversation `target` the REPL `source` has now, for a fork.

        A hard link costs nothing and is a true copy, since every save replaces the file rather than
        writing into it. Where linking fails, such as on a file system without hard links, `target`
        starts with a fresh REPL.
        """
        source_path, target_path = self.path(source), self.path(target)
        if source_path is None or target_path is None:
            return
        try:
            await run_sync(_link, source_path, target_path)
        except OSError as exc:
            _logger.warning('Could not copy the REPL state to %s: %s', target_path, exc)

    async def delete(self, conversation_id: str) -> None:
        """Remove `conversation_id`'s REPL, including one a save still in flight would leave."""
        path = self.path(conversation_id)
        if path is None:
            return
        # Counted on the event loop before the unlink starts, so a write in flight sees it once it lands.
        self._deletions[conversation_id] = self._deletions.get(conversation_id, 0) + 1
        try:
            await run_sync(_unlink, path)
        except OSError as exc:
            _logger.warning('Could not delete the REPL state %s: %s', path, exc)

    def _run_path(self, ctx: RunContext[object]) -> Path | None:
        conversation_id = ctx.conversation_id
        return None if conversation_id is None else self.path(conversation_id)

    def _write_unless_deleted(self, path: Path, state: bytes, deletions: int) -> None:
        """Write `state`, then remove it again if `delete` ran meanwhile.

        Either `delete` counted before the check below, which then removes the file, or it unlinks
        after this replaced the file; both orders leave no REPL behind.
        """
        _write_atomically(path, state)
        if self._deletions.get(path.stem, 0) != deletions:
            path.unlink(missing_ok=True)


def _read_private(path: Path) -> bytes:
    """Read `path` once its directory passes `check_private_dir` and the file is one this user wrote.

    Tightening the directory cannot say who wrote a file already in it, so the file itself must be a regular
    file this user owns that no one else can write, as the store's own saves leave it; any other is refused.
    A missing directory or file raises `FileNotFoundError`.
    """
    check_private_dir(path.parent, 'REPL state directory', 'read the REPL state from it')
    # `O_NONBLOCK` so a FIFO planted in the directory is refused below instead of blocking the open.
    # `O_BINARY` so Windows doesn't open a text-mode descriptor, which would rewrite `\r\n` and stop at `0x1A`.
    flags = os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, 'rb') as stream:
        _check_written_by_store(os.fstat(descriptor), path, 'load')
        return stream.read()


def _check_written_by_store(st: os.stat_result, path: Path, action: str) -> None:
    """Refuse a state file that is not a regular file this user owns and no one else can write."""
    geteuid = getattr(os, 'geteuid', None)
    # Off POSIX (Windows) there is no owner to compare, and the mode bits only say whether the file is read-only.
    if not stat.S_ISREG(st.st_mode) or (
        geteuid is not None and (st.st_uid != geteuid() or stat.S_IMODE(st.st_mode) & 0o022)
    ):
        raise PermissionError(f'REPL state {str(path)!r} was not written by this store; refusing to {action} it.')


def _private_dir_exists(directory: Path, purpose: str) -> bool:
    """Whether `directory` exists, once it passes `check_private_dir`; a missing one leaves nothing to change."""
    try:
        check_private_dir(directory, 'REPL state directory', purpose)
    except FileNotFoundError:
        return False
    return True


def _unlink(path: Path) -> None:
    if _private_dir_exists(path.parent, 'remove the REPL state from it'):
        path.unlink(missing_ok=True)


def _link(source: Path, target: Path) -> None:
    if not _private_dir_exists(target.parent, 'copy the REPL state there'):
        return
    # Cleared even when `source` has no REPL, so a file left under `target` cannot reach the fork.
    target.unlink(missing_ok=True)
    try:
        st = os.lstat(source)
    except FileNotFoundError:
        return
    # Checked as `load` checks it, since the link under `target` would pass `load`'s checks whatever `source` was.
    _check_written_by_store(st, source, 'copy')
    # Link `source` itself, not what a symlink swapped in meanwhile points at, where the platform lets us choose.
    os.link(source, target, follow_symlinks=os.link not in os.supports_follow_symlinks)


def _write_atomically(path: Path, state: bytes) -> None:
    """Replace `path` atomically, so a reader or a hard-linked fork never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    check_private_dir(path.parent, 'REPL state directory', 'save the REPL state there')
    # `mkstemp` creates the file owner-only: the state holds whatever the REPL did.
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.')
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(state)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@dataclass
class PersistentRepl(Generic[AgentDepsT]):
    """One run's link between its REPL and a `CodeModeReplStore`, shared by the run's step copies."""

    store: CodeModeReplStore[AgentDepsT]
    limits: ResourceLimits
    """The run's resolved resource limits, which a restored REPL must have been saved under."""
    ctx: RunContext[AgentDepsT] | None = None
    """The context the REPL is saved under at the end of the run. While it is unset, nothing is saved."""
    began: bool = False
    """Set by the run's first `run_code` call, so the store is loaded at most once per run."""
    pending: bytes | None = None
    """Loaded from the store and not yet restored into a session."""
    restarted: bool = False

    async def begin(self, ctx: RunContext[AgentDepsT]) -> None:
        """Load the saved state on the run's first `run_code` call."""
        if self.began:
            return
        self.began = True
        try:
            self.pending = await self.store.load(ctx)
        except Exception as error:
            # Leave `ctx` unset: the store may still hold a state this run could not read, which its
            # fresh REPL must not replace. Only `restart: true` sets it again, to discard that state.
            _logger.warning(
                'CodeMode could not load the saved REPL state, so this run starts fresh '
                'and saves over it only on a restart: %s',
                error,
            )
            return
        self.ctx = ctx

    async def restore(self, run_state: MontyRunState, *, limits: ResourceLimits, use_portal: bool) -> bool:
        """Load the pending state into the run's first session; return whether it was restored.

        A state saved under other resource limits, or one Monty cannot load, such as a truncated dump
        or one from an incompatible Monty version, is dropped, and the run continues in a fresh REPL,
        type-checked like any other.
        """
        if self.pending is None:
            return False
        decoded = self._decode(self.pending)
        if decoded is None:
            self.pending = None
            _logger.warning(
                'CodeMode is not restoring the saved REPL state, which was saved in another format or under '
                'other resource limits, so this run starts fresh'
            )
            return False
        session = await run_state.get_session(
            type_check=False, type_check_stubs=None, limits=limits, use_portal=use_portal
        )
        self.pending = None
        dump, file_digests = decoded
        try:
            await call_monty(run_state.portal, session.load_session, dump)
        except MontyError as error:
            _logger.warning('CodeMode could not restore the saved REPL state, so this run starts fresh: %s', error)
            # A session that failed to load refuses another load, so the next checkout starts a new one.
            await run_state.reset()
            return False
        run_state.has_executed_feed = True
        # The files tool results handed the saved session, so one it kept is still rebuilt when a snippet returns it.
        run_state.file_digests = file_digests
        return True

    def restart(self, ctx: RunContext[AgentDepsT]) -> None:
        """Record `restart: true`: the saved state is not restored, and is forgotten if nothing replaces it."""
        self.began = True
        self.ctx = ctx
        self.pending = None
        self.restarted = True

    def skip_save(self) -> None:
        """Leave the stored state as it is, for a run whose REPL may still be mid-snippet at exit."""
        self.ctx = None

    async def save(self, run_state: MontyRunState) -> None:
        """Save the REPL as the run leaves it, before the run state closes.

        Shielded, so a cancelled run still saves, and bounded by `SAVE_TIMEOUT_SECONDS`. A REPL a
        failure reset (a timeout, a crash, a cancelled snippet) and no later snippet rebuilt keeps
        the state saved before this run, as does a run whose `load` failed and that did not restart.
        """
        ctx = self.ctx
        if ctx is None:
            return
        with anyio.move_on_after(SAVE_TIMEOUT_SECONDS, shield=True) as scope:
            try:
                await self._save(ctx, run_state)
            except Exception as error:
                _logger.warning('CodeMode could not save the REPL state, so the store keeps the last one: %s', error)
        if scope.cancelled_caught:
            _logger.warning(
                'CodeMode stopped saving the REPL state after %s seconds, so the store keeps the last one',
                SAVE_TIMEOUT_SECONDS,
            )

    async def _save(self, ctx: RunContext[AgentDepsT], run_state: MontyRunState) -> None:
        session = run_state.session
        if session is None:
            if self.restarted:
                await self.store.save(ctx, None)
            return
        dump = await call_monty(run_state.portal, session.dump)
        record = json.dumps(sorted(run_state.file_digests)).encode() + b'\n'
        await self.store.save(ctx, _STATE_HEADER + self._limits_line() + record + dump)

    def _limits_line(self) -> bytes:
        return json.dumps(self.limits, sort_keys=True).encode() + b'\n'

    def _decode(self, state: bytes) -> tuple[bytes, set[str]] | None:
        """The Monty dump and file record in `state`, or `None` when it was saved in another format or under other limits."""
        v1_prefix = _V1_STATE_HEADER + self._limits_line()
        if state.startswith(v1_prefix):
            return state[len(v1_prefix) :], set()
        prefix = _STATE_HEADER + self._limits_line()
        if not state.startswith(prefix):
            return None
        record, newline, dump = state[len(prefix) :].partition(b'\n')
        if not newline:
            return None
        try:
            digests = _FILE_RECORD.validate_json(record)
        except ValidationError:
            return None
        return dump, set(digests)
