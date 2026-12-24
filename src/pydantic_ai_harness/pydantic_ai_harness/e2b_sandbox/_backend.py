"""An E2B sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK assumptions verified 2026-09-09 against E2B 2.46.4 and 2.34.0: `connect` resumes
paused workspaces, with a 300-second lifetime unless it is given `timeout`; commands use
`/bin/bash -l -c`, the SDK command timeout does not kill the process, and command handles
accumulate output. `create(lifecycle=...)` exists from 2.48.0, the package floor. Re-check
https://github.com/e2b-dev/E2B/blob/main/packages/python-sdk/e2b/sandbox_async/main.py and
https://github.com/e2b-dev/E2B/blob/main/packages/python-sdk/e2b/sandbox_async/commands/command.py
before changing acquisition or deadline behavior.

Exception types verified 2026-09-25 against E2B 2.51.0
(https://github.com/e2b-dev/E2B/blob/main/packages/python-sdk/e2b/exceptions.py): a missing key or
a 401 is `AuthenticationException`; a gone sandbox is `SandboxNotFoundException` from the control
plane and a `TimeoutException` from envd (its proxy's 502); a 429 is `RateLimitException`, a
`SandboxException` subclass; a create the API refuses is a `SandboxException` carrying its 4xx
`status_code`; a 503 is `ServiceBusyException` (new in 2.48.0, hence the floor),
which is not. envd types only a missing path; its other path failures arrive as a 400
(`InvalidArgumentException`) or a 500 (`SandboxException`) whose message carries envd's wording
or Go's errno text, which `_path_error` reads.

E2B's `desktop` template has Xvfb, XFCE (`startxfce4`), `xdotool`, `xwininfo`, `scrot`, `setsid` and
`google-chrome` installed. It starts no X server when the sandbox boots: E2B's `e2b-desktop` package starts its
own, and this backend starts its own with Xvfb.
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
import shlex
import time
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING

import anyio
import anyio.lowlevel

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    Workspace,
    WorkspaceAccessError,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceGoneError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._sandbox_lifecycle import SandboxState
from pydantic_ai_harness._workspace_provider import (
    absolute_path,
    check_env_types,
    check_provider,
    check_timeout,
    command_argv,
    lifecycle_span,
    require_asyncio,
    running_on_asyncio,
    safe_credential_reason,
    stop_shielded,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DISPLAY, start_display_script, wait_until_ready_script, x11_display

if TYPE_CHECKING:
    from e2b import SandboxNetworkOpts

    from pydantic_ai.workspaces import WorkspaceCommand

__all__ = ('E2BSandboxBackend',)

try:
    import e2b
except ImportError as _import_error:
    raise ImportError('Install `pydantic-ai-harness[e2b]` to use E2BSandbox.') from _import_error

logger = logging.getLogger(__name__)

_AUTH_MESSAGE = 'E2B rejected the credentials. Set a valid E2B_API_KEY in the environment, or pass a configured `e2b.E2B` as `client=`.'
_MISSING_KEY_MESSAGE = (
    'No E2B API key found. Set E2B_API_KEY in the environment, or pass a configured `e2b.E2B` as `client=`.'
)


def _is_forbidden(error: BaseException) -> bool:
    """Whether E2B answered HTTP 403, which the SDK raises as a plain `SandboxException`."""
    return isinstance(error, e2b.SandboxException) and error.status_code == 403


def _auth_error(error: Exception) -> WorkspaceAccessError:
    """Report rejected or missing credentials without saying anything about the sandbox itself."""
    # The SDK raises `API key is required` itself, before any request, when no key is configured.
    if isinstance(error, e2b.AuthenticationException) and str(error).startswith('API key is required'):
        return WorkspaceAccessError(_MISSING_KEY_MESSAGE)
    return WorkspaceAccessError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}')


# envd's own messages and Go's errno text, most specific first: making a directory where a file
# exists says both "already exists" and "not a directory", and "is not a directory" must not
# match "is a directory".
_PATH_ERRORS: tuple[tuple[str, type[OSError]], ...] = (
    ('already exists', FileExistsError),
    ('permission denied', PermissionError),
    ('not a directory', NotADirectoryError),
    ('path is a file', NotADirectoryError),
    ('is a directory', IsADirectoryError),
)

# The most E2B's Hobby plan allows, so the default works on every plan; Pro plans allow 86_400.
DEFAULT_SANDBOX_TIMEOUT = 3_600

# Bound the sandbox-create call so a wedged control plane cannot hang acquisition.
_CREATE_TIMEOUT = 120

# Bounds the backend's own short commands (`_probe` and the `setsid` check).
_INTERNAL_EXEC_TIMEOUT = 10

# A buffered upload's deadline: the SDK's default request timeout plus the transfer time at a
# conservative 2 Mbit/s.
_UPLOAD_BASE_TIMEOUT = 60
_UPLOAD_MIN_BYTES_PER_SECOND = 256 * 1024

# E2B's own command `timeout` bounds the event stream and leaves the command running, so it is
# switched off (0 is the SDK's "no limit") and the deadline is enforced client-side instead,
# with a kill at expiry. See `E2BSandboxBackend.run`.
_SDK_STREAM_UNBOUNDED = 0

# The local backend's cap and preview: the SDK's handle keeps all of a command's output in memory.
_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_CHARS = 64 * 1024

_DESKTOP_TEMPLATE = 'desktop'


_XVFB_LOG = '/tmp/pydantic-ai-xvfb.log'

_XFCE_LOG = '/tmp/pydantic-ai-xfce.log'

_XFCE_IS_VISIBLE = 'xdotool search --onlyvisible --class xfdesktop >/dev/null 2>&1'
"""A command that succeeds when XFCE's desktop window is visible on `DISPLAY`."""

_START_DESKTOP = start_display_script(_XVFB_LOG, with_desktop=False) + (
    f'if command -v startxfce4 >/dev/null && ! {_XFCE_IS_VISIBLE}; then '
    f'setsid startxfce4 >{_XFCE_LOG} 2>&1 9>&- & '
    + wait_until_ready_script(_XFCE_IS_VISIBLE, '$!', 'the XFCE desktop', _XFCE_LOG)
    + 'fi'
)
"""Start an X display of the size `$1`, such as `1280x800`, unless one runs, then start the XFCE desktop.

XFCE starts whenever its desktop window isn't visible, so an XFCE that crashed comes back. The script then waits up to
10 seconds for that window, so the first screenshot isn't black. It fails if XFCE exits first or the window never
appears. A template without XFCE gets a display with no window manager. Output goes to log files, because E2B keeps a
command open while a program it started in the background still holds the command's output.
"""


# Checked before an operation reaches the SDK: its HTTP and RPC calls run under `asyncio.wait_for`, which
# raises 'no running event loop' on Trio, and E2B's own error wrapping can even report that as a sandbox timeout.
_ASYNCIO_ONLY = 'E2B needs the asyncio event loop: the E2B SDK runs every request on asyncio.'


def _path_error(error: Exception, path: str) -> OSError | None:
    """The builtin path error an untyped envd failure describes, or `None` if it is not one."""
    message = str(error).lower()
    for marker, builtin in _PATH_ERRORS:
        if marker in message:
            return builtin(f'{error} (in the E2B sandbox: {path!r})')
    return None


async def _file_entry(sandbox: e2b.AsyncSandbox, entry: e2b.EntryInfo, user: str) -> FileEntry:
    """The protocol entry for `entry`, with `is_dir` and `size` following a symlink.

    envd describes a symlink with the link's own size and, as `symlink_target`, the path it
    resolves to, so a symlink entry is completed by stat-ing that target. A dangling link, which
    envd reports with itself as the target, reads as a file with no size.
    """
    target: e2b.EntryInfo | None = entry
    if entry.symlink_target is not None:
        try:
            target = await sandbox.files.get_info(
                posixpath.join(posixpath.dirname(entry.path), entry.symlink_target), user=user
            )
        except e2b.FileNotFoundException:
            target = None
        if target is not None and target.symlink_target is not None:
            target = None
    is_dir = target is not None and target.type is e2b.FileType.DIR
    # A directory's reported size is an implementation detail of the underlying filesystem
    # rather than a content length, so report none for it, like the built-in backends.
    size = None if target is None or is_dir else target.size
    return FileEntry(name=entry.name, path=entry.path, is_dir=is_dir, size=size)


def _not_found(path: str | None) -> FileNotFoundError:
    """The protocol's missing-path error; `path` is `None` when the failing operation names no path, like `run`."""
    return FileNotFoundError(f'No such file or directory in the E2B sandbox: {path!r}')


def _unavailable_message(sandbox_id: str, *, found: bool, idle: bool = False) -> str:
    """Say the sandbox is gone; only one E2B still knows about (`found`) may merely be paused."""
    timeouts = '`sandbox_timeout` or `idle_timeout`' if idle else '`sandbox_timeout`'
    reason = (
        f'it was killed, or it was paused when its {timeouts} ran out (a later run that attaches to it resumes it)'
        if found
        else 'it was killed'
    )
    return (
        f'The E2B sandbox {sandbox_id!r} is no longer running: {reason}. '
        "Pass `workspace='new'` to start a fresh sandbox."
    )


def _is_lifetime_refusal(error: e2b.SandboxException) -> bool:
    """Whether E2B refused the requested `sandbox_timeout`, e.g. `400: Timeout cannot be greater than 1 hours`."""
    status = error.status_code
    # E2B can also return HTTP 400 for a transport i/o timeout during creation.
    return status is not None and 400 <= status < 500 and 'timeout cannot be greater than' in str(error).lower()


# Status whose create refusal no retry can fix: an unknown template (401/403 are handled as access errors).
_REFUSED_CREATE_STATUSES = frozenset({404})


def _is_create_refusal(error: e2b.SandboxException) -> bool:
    """Whether E2B refused the create request itself, so retrying it cannot succeed.

    An allowlist rather than every 4xx: E2B has answered `400: reading failed: read tcp ...
    i/o timeout` for a transient upstream failure, and ending the run on a status we do not
    recognise costs more than retrying it.
    """
    return error.status_code in _REFUSED_CREATE_STATUSES or _is_lifetime_refusal(error)


def _refused_message(context: str, error: e2b.SandboxException) -> str:
    message = f'{context}: {error}'
    if _is_lifetime_refusal(error):
        message += ' Hobby plans allow at most 3600 seconds; pass `E2BSandbox(sandbox_timeout=3600)`.'
    return message


class E2BSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsDisplay):
    """An [E2B](https://e2b.dev) sandbox as a Pydantic AI [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend].

    Commands and file operations run inside an E2B microVM, not on the host.

    Building one does no I/O. The first operation creates or attaches to a workspace, and the
    typed `e2b.AsyncSandbox` is available through `get_sandbox()`. The backend does not kill the
    sandbox; killing it is the application's job.

    Commands run as one-shot operations, with complete output returned after they finish.

    Every command runs through `/bin/bash -l -c`, so an argv sequence is quoted into a single
    shell word string first and login startup files run before the command does; a
    `shell=True` string runs under `/bin/sh -c` inside that login shell. E2B's own
    command `timeout` abandons the output stream and leaves the command running, so the
    deadline is enforced client-side instead. On timeout or cancellation (including while
    starting), a separate command signals the process group when `setsid` is available.
    Custom templates without `setsid` fall back to stopping the command leader only.

    The E2B SDK runs every request on asyncio, so under Trio every operation raises
    `UserError` before it reaches E2B.

    With `desktop`, the sandbox's display starts the first time it is used. A custom template needs `xdotool`,
    `xwininfo` (`x11-utils`), `scrot`, `setsid`, and Xvfb unless an X server runs, which the first use installs with
    `apt-get` if it can. It also needs `startxfce4` for the XFCE desktop, which isn't installed for you.

    Args:
        sandbox: A live `e2b.AsyncSandbox` you already have. Whoever created it owns killing it.
        client: An `e2b.E2B` to create or attach with, for its API key and other connection
            settings; `E2B_API_KEY` and the rest of the environment when `None`.
        ref: Identity of an existing sandbox to attach to on first use.
        template: E2B template name or ID a newly created sandbox runs; E2B's default when `None`.
            An unknown template raises `WorkspaceUnavailableError` on first use. Custom templates
            need `/bin/bash` and `/bin/sh`; without `setsid`, stop targets only the leader.
        allow_internet_access: Whether a newly created sandbox may reach the internet.
        sandbox_timeout: Total lifetime of the sandbox in seconds, applied when it is created and
            again when attaching to it. When it runs out, E2B pauses the sandbox rather than
            killing it, and attaching resumes it. The default, 3600, is the most E2B's Hobby plan
            allows; Pro plans allow up to 86400. With `idle_timeout`, it is instead the most the backend
            extends the lifetime to, from its first use, and a value over your plan's limit isn't refused
            up front: the sandbox pauses at the plan's limit.
        idle_timeout: Seconds without a command or file operation after which E2B pauses the sandbox.
            Each operation extends the sandbox's lifetime with E2B's `set_timeout` as it starts, but
            never past `sandbox_timeout` from when the backend first used it. Time between operations,
            such as model turns, counts as idle, and one command must finish within `idle_timeout`.
            `None` keeps the fixed `sandbox_timeout` lifetime.
        working_dir: Absolute directory commands start in and relative paths resolve against.
            E2B has no create-time working directory, so this is applied per command, including
            on an attached sandbox; `None` uses the sandbox's own default, discovered with
            `pwd -P` on first use.
        env: Environment variables every command gets, on a created or an attached sandbox;
            per-command `env` is layered on top. Nothing is read from the host environment.
        network: E2B's network options for a newly created sandbox, passed to `Sandbox.create`
            unchanged: egress allow and deny lists, and `rules` that set headers on requests to a
            host, from E2B's proxy outside the sandbox. An attached sandbox keeps the options it
            was created with.
        desktop: Give the sandbox a screen for
            [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for 1280x800, or
            a `(width, height)`. Without a `template`, a new sandbox uses E2B's `desktop` template.
    """

    def __init__(
        self,
        *,
        sandbox: e2b.AsyncSandbox | None = None,
        client: e2b.E2B | None = None,
        ref: WorkspaceRef | None = None,
        template: str | None = None,
        allow_internet_access: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        network: SandboxNetworkOpts | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> None:
        if ref is not None:
            check_provider(ref, 'e2b')
        if sandbox is not None and ref is not None:
            raise ValueError('pass either `sandbox` or `ref`, not both')
        check_env_types(env)
        if type(sandbox_timeout) is not int or sandbox_timeout < 1:
            raise ValueError(f'sandbox_timeout must be an integer of at least 1, got {sandbox_timeout!r}.')
        if idle_timeout is not None and (type(idle_timeout) is not int or idle_timeout < 1):
            raise ValueError(f'idle_timeout must be an integer of at least 1 or None, got {idle_timeout!r}.')
        self._ref = ref if sandbox is None else WorkspaceRef(provider='e2b', id=sandbox.sandbox_id)
        self._sandbox = sandbox
        self._client = client
        self._user = 'user'
        self._working_dir = absolute_path('working_dir', working_dir)
        # `working_dir()` must return a canonical absolute path: the configured one, or the
        # sandbox's default, resolved once with `pwd -P`.
        self._resolved_working_dir: str | None = None
        self._lock = anyio.Lock()
        # A sandbox this backend created still needs its `working_dir` made.
        self._working_dir_pending = False
        self._acquisition: asyncio.Task[e2b.AsyncSandbox] | None = None
        self._template = template
        self._sandbox_timeout = sandbox_timeout
        self._idle_timeout = idle_timeout
        # Monotonic times: when the sandbox pauses unless extended, and past which it is never extended.
        # A sandbox passed in has an unknown lifetime, so its first operation extends it and starts the deadline.
        self._expires_at = 0.0
        self._deadline: float | None = None
        self._env = dict(env) if env is not None else None
        self._allow_internet_access = allow_internet_access
        self._network = network
        self._probe_setsid = template is not None or sandbox is not None or ref is not None
        if desktop and template is None:
            self._template = _DESKTOP_TEMPLATE
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'E2B sandbox {self.ref.id if self.ref else "(not created)"}',
            start_script=_START_DESKTOP,
        )
        if self._display:
            self._env = {'DISPLAY': DISPLAY, **(self._env or {})}
        self._setsid: bool | None = None
        self._setsid_lock = anyio.Lock()

    async def get_sandbox(self) -> e2b.AsyncSandbox:
        """Return the typed `e2b.AsyncSandbox`, for E2B features the workspace API does not cover.

        On a backend with no sandbox yet, this creates one (which E2B bills) or attaches to the one
        `ref` names, just like the first operation; attaching resumes a paused sandbox. Attaching by
        `ref` to a sandbox that no longer exists raises `WorkspaceUnavailableError`; it does not
        create a replacement. After that it returns the cached handle without checking that the
        sandbox is still running: one killed elsewhere surfaces on the next operation. Calling this
        does not make you responsible for killing the sandbox; whoever holds the `ref` decides, as before.
        """
        if self._ref is None and running_on_asyncio():
            # An AnyIO shield cannot stop native Task.cancel(); the backend owns this task
            # until it has recorded the paid sandbox, even if every caller leaves.
            task = self._acquisition
            if task is None:
                task = asyncio.create_task(self._acquire_detached(), name='e2b-sandbox-acquisition')
                # Waiting callers still get the failure; this only stops asyncio reporting it as
                # never retrieved when every caller was cancelled first.
                task.add_done_callback(lambda done: done.cancelled() or done.exception())
                self._acquisition = task
            # `asyncio.wait`, not `asyncio.shield`: on 3.14 a shield cancelled before its task fails
            # reports that failure to the loop exception handler even though it is retrieved above.
            await asyncio.wait([task])
            return task.result()
        return await self._acquire()

    async def _sandbox_for_operation(self) -> e2b.AsyncSandbox:
        """`get_sandbox()` for the backend's own operations, which all make E2B requests."""
        # Also for a sandbox the caller passed in: `get_sandbox()` returns that one on Trio too.
        require_asyncio(_ASYNCIO_ONLY)
        sandbox = await self.get_sandbox()
        await self._keep_alive(sandbox)
        return sandbox

    @property
    def _initial_timeout(self) -> int:
        """The lifetime requested on create and attach."""
        if self._idle_timeout is None:
            return self._sandbox_timeout
        return min(self._idle_timeout, self._sandbox_timeout)

    async def _keep_alive(self, sandbox: e2b.AsyncSandbox) -> None:
        """Reset an `idle_timeout`, up to the `sandbox_timeout` deadline.

        At most once per tenth of it, so a busy run makes few `set_timeout` requests and an unused
        sandbox still pauses between 90% and 100% of `idle_timeout` after its last use.
        """
        if self._idle_timeout is None:
            return
        now = time.monotonic()
        if self._deadline is None:
            self._deadline = now + self._sandbox_timeout
        # Within a second of the deadline, the last extension already reaches it.
        if self._expires_at - now > self._idle_timeout * 0.9 or self._expires_at > self._deadline - 1:
            return
        timeout = min(self._idle_timeout, int(self._deadline - now))
        if timeout < 1:
            return
        try:
            await sandbox.set_timeout(timeout)
        except Exception:
            # The operation itself reports a sandbox that is gone; a failed extension is retried next time.
            logger.warning('Could not extend the timeout of E2B sandbox %s', sandbox.sandbox_id, exc_info=True)
            return
        self._expires_at = now + timeout

    async def _acquire_detached(self) -> e2b.AsyncSandbox:
        try:
            return await self._acquire()
        finally:
            self._acquisition = None

    async def _acquire(self) -> e2b.AsyncSandbox:
        async with self._lock:
            if (sandbox := self._sandbox) is None:
                # Checked here, not in `get_sandbox`: a sandbox the caller passed in is returned as is.
                require_asyncio(_ASYNCIO_ONLY)
                ref = self._ref
                with lifecycle_span(self, 'e2b', attach=ref is not None):
                    sandbox = await self._attach(ref.id) if ref is not None else await self._create()
                    if ref is None:
                        # Recorded at creation, so the id can be found whatever ends the run before it is stored.
                        logger.info('Created E2B sandbox %s', sandbox.sandbox_id)
                    # Record the new sandbox before setup, so a failed mkdir still leaves
                    # a ref the caller can use to clean up the billed sandbox.
                    self._sandbox = sandbox
                    now = time.monotonic()
                    self._expires_at = now + self._initial_timeout
                    self._deadline = now + self._sandbox_timeout
                    self._ref = WorkspaceRef(provider='e2b', id=sandbox.sandbox_id)
                    self._working_dir_pending = ref is None and self._working_dir is not None
                    await self._make_pending_working_dir(sandbox)
            else:
                await self._make_pending_working_dir(sandbox)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return sandbox

    async def _make_pending_working_dir(self, sandbox: e2b.AsyncSandbox) -> None:
        if not self._working_dir_pending:
            return
        assert self._working_dir is not None
        # Retried on every acquisition until it succeeds, so one failed mkdir does not leave
        # later commands running in a missing directory.
        with anyio.CancelScope(shield=True):
            async with self._sdk_errors(sandbox.sandbox_id, 'Could not create working_dir', self._working_dir):
                await sandbox.files.make_dir(self._working_dir, user=self._user)
        self._working_dir_pending = False

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._ref

    @asynccontextmanager
    async def _sdk_errors(self, sandbox_id: str | None, context: str, path: str | None = None) -> AsyncGenerator[None]:
        """Raise E2B's exceptions as the protocol's typed failures; see `_translate`."""
        try:
            yield
        except Exception as error:
            translated = await self._translate(error, context, path, sandbox_id)
            if translated is error:
                raise
            raise translated from error

    async def _translate(self, error: Exception, context: str, path: str | None, sandbox_id: str | None) -> Exception:
        """Map one E2B exception onto the protocol's typed failures, or return it unchanged.

        Rejected credentials and a gone sandbox end the run. E2B types an unanswered envd request
        as `TimeoutException` (the SDK's command timeout is disabled); after a liveness probe, a
        gone sandbox is unavailable, anything else is transient. It is not a
        `WorkspaceTimeoutError`, which is reserved for a command's own `timeout=`. Other SDK
        errors mean the operation failed. Rate limits, a busy service, transport failures, and
        anything E2B does not type come back unchanged to propagate as transient, for durable
        engines to retry.
        """
        if isinstance(error, e2b.InvalidArgumentException) and 'cwd ' in str(error) and 'does not exist' in str(error):
            # Only `run` passes a cwd, and it is always the configured `working_dir`: typically an
            # attached sandbox that never had it, since a created one gets it made.
            return WorkspaceError(
                f'working_dir {self._working_dir!r} does not exist in E2B sandbox {sandbox_id}. '
                'Create it there, or pass a working_dir that exists.'
            )
        if isinstance(error, e2b.AuthenticationException):
            return _auth_error(error)
        if isinstance(error, e2b.SandboxNotFoundException) and sandbox_id is not None:
            return WorkspaceGoneError(_unavailable_message(sandbox_id, found=False))
        if isinstance(error, e2b.FileNotFoundException):
            return _not_found(path)
        if (
            path is not None
            and type(error) in (e2b.SandboxException, e2b.InvalidArgumentException)
            and (path_error := _path_error(error, path)) is not None
        ):
            return path_error
        if _is_forbidden(error):
            return _auth_error(error)
        if isinstance(error, e2b.TimeoutException):
            sandbox = self._sandbox
            if sandbox is not None and not await _is_running(sandbox):
                return WorkspaceUnavailableError(
                    _unavailable_message(sandbox.sandbox_id, found=True, idle=self._idle_timeout is not None)
                )
            return error
        if isinstance(error, e2b.SandboxException) and not isinstance(error, e2b.RateLimitException):
            return WorkspaceError(f'{context}: {error}')
        return error

    async def read_bytes(self, path: str) -> bytes:
        sandbox = await self._sandbox_for_operation()
        # envd reports FIFOs as files, and its read of one without a writer waits out the SDK's
        # 60-second request timeout. Probe via the shell before asking envd to open the path (also
        # follows links).
        context = f'Could not read {path!r}'
        probe = await self._probe(['test', '-p', path], context)
        if probe.exit_code == 0:
            raise OSError(f'{context}: FIFO reads are not supported')
        async with self._sdk_errors(sandbox.sandbox_id, context, path):
            return bytes(await sandbox.files.read(path, 'bytes', user=self._user))

    async def write_bytes(self, path: str, data: bytes) -> None:
        sandbox = await self._sandbox_for_operation()
        async with self._sdk_errors(sandbox.sandbox_id, f'Could not write {path!r}', path):
            # The SDK bounds a buffered upload by one whole-request deadline, and 0 means none: keep
            # its 60 s for small files and allow a slow link's throughput for large ones.
            deadline = _UPLOAD_BASE_TIMEOUT + len(data) / _UPLOAD_MIN_BYTES_PER_SECOND
            # The SDK annotates `data` with a bare `IO`, which leaves the method's type partly unknown.
            await sandbox.files.write(path, data, user=self._user, request_timeout=deadline)  # pyright: ignore[reportUnknownMemberType]

    async def stat(self, path: str) -> FileEntry:
        sandbox = await self._sandbox_for_operation()
        async with self._sdk_errors(sandbox.sandbox_id, f'Could not stat {path!r}', path):
            return await _file_entry(sandbox, await sandbox.files.get_info(path, user=self._user), self._user)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        sandbox = await self._sandbox_for_operation()
        async with self._sdk_errors(sandbox.sandbox_id, f'Could not list {path!r}', path):
            # `depth=1` is E2B's non-recursive listing, as the protocol asks.
            entries = await sandbox.files.list(path, depth=1, user=self._user)
        resolved: list[FileEntry | None] = [None] * len(entries)
        failures: list[Exception | None] = [None] * len(entries)
        limit = anyio.Semaphore(16)

        async def resolve(index: int, entry: e2b.EntryInfo) -> None:
            # Symlinks need an envd round trip; cap concurrent lookups without
            # changing the order returned by the listing.
            async with limit:
                try:
                    resolved[index] = await _file_entry(sandbox, entry, self._user)
                except Exception as error:
                    # Keep each entry's path and the original SDK exception out of
                    # ExceptionGroup; transient failures must retain their identity.
                    failures[index] = error

        async with anyio.create_task_group() as group:
            for index, entry in enumerate(entries):
                group.start_soon(resolve, index, entry)
        for index, error in enumerate(failures):
            if error is not None:
                async with self._sdk_errors(sandbox.sandbox_id, f'Could not list {path!r}', entries[index].path):
                    raise error
        return [entry for entry in resolved if entry is not None]

    async def make_dir(self, path: str) -> None:
        sandbox = await self._sandbox_for_operation()
        async with self._sdk_errors(sandbox.sandbox_id, f'Could not create directory {path!r}', path):
            await sandbox.files.make_dir(path, user=self._user)

    async def remove(self, path: str) -> None:
        sandbox = await self._sandbox_for_operation()
        context = f'Could not remove {path!r}'
        async with self._sdk_errors(sandbox.sandbox_id, context, path):
            exists = await sandbox.files.exists(path, user=self._user)
        # envd removes with `os.RemoveAll`, which succeeds on a missing path; the protocol
        # reports that as `FileNotFoundError`. envd's stat follows links, so a dangling
        # symlink reads as missing; it is still removed itself.
        if not exists and (await self._probe(['test', '-L', path], context)).exit_code != 0:
            raise _not_found(path)
        # The removal is recursive, so refuse the working directory and its ancestors, like the
        # built-in backends. The leaf stays unresolved: removing a link removes only the link.
        root = await self.working_dir()
        parent = await Workspace(self).realpath(posixpath.dirname(path))
        target = posixpath.normpath(posixpath.join(parent, posixpath.basename(path)))
        if root == target or root.startswith(target.rstrip('/') + '/'):
            raise ValueError('cannot remove the workspace root or its ancestor')
        async with self._sdk_errors(sandbox.sandbox_id, context, path):
            await sandbox.files.remove(path, user=self._user)

    async def exists(self, path: str) -> bool:
        sandbox = await self._sandbox_for_operation()
        async with self._sdk_errors(sandbox.sandbox_id, f'Could not check {path!r}', path):
            return await sandbox.files.exists(path, user=self._user)

    async def _create(self) -> e2b.AsyncSandbox:
        """Provision a fresh E2B sandbox.

        E2B may create the sandbox before its response arrives. The acquisition task survives
        caller cancellation, and the shield keeps this call running too; `_CREATE_TIMEOUT`
        bounds the SDK request, though a response lost after remote creation cannot be recovered. A request E2B refuses
        (rejected credentials, an unknown template, a lifetime over the plan's limit) is
        `WorkspaceUnavailableError`: retrying it cannot succeed. Any other 4xx keeps the upstream error.
        """
        with anyio.move_on_after(_CREATE_TIMEOUT, shield=True):
            async with self._sdk_errors(None, 'Could not start E2B sandbox'):
                try:
                    return await _sandboxes(self._client).create(
                        template=self._template,
                        timeout=self._initial_timeout,
                        envs=dict(self._env) if self._env is not None else None,
                        allow_internet_access=self._allow_internet_access,
                        network=self._network,
                        # Pause at the end of the lifetime instead of killing, so the files survive.
                        lifecycle={'on_timeout': 'pause'},
                    )
                except e2b.SandboxException as error:
                    if error.status_code in (401, 403):
                        raise _auth_error(error) from error
                    if not _is_create_refusal(error):
                        raise
                    raise WorkspaceUnavailableError(_refused_message('Could not start E2B sandbox', error)) from error
        # A transient failure like any unreachable service: it propagates for durable engines to
        # retry, with a message that says what did not answer.
        raise TimeoutError(
            f'E2B sandbox creation did not complete within {_CREATE_TIMEOUT}s; '
            'the E2B control plane may be unreachable.'
        )

    async def _attach(self, sandbox_id: str) -> e2b.AsyncSandbox:
        """Attach to an E2B sandbox that already exists, without taking over its lifecycle.

        E2B resumes a paused sandbox on connect, so attaching to one that was paused restarts
        it; a sandbox that is gone raises `WorkspaceUnavailableError` rather than resolving to
        a dead environment. Nothing is recreated in its place; a run that expected files there
        must be told they are gone, not handed an empty workspace. A lifetime over the plan's
        limit is refused like on create, as `WorkspaceUnavailableError`.
        """
        context = f'Could not connect to E2B sandbox {sandbox_id!r}'
        async with self._sdk_errors(sandbox_id, context):
            try:
                # Without `timeout`, a resumed sandbox gets E2B's 300 seconds; a running one keeps
                # the longer of its current and the given lifetime.
                return await _sandboxes(self._client).connect(sandbox_id, timeout=self._initial_timeout)
            except e2b.SandboxException as error:
                if type(error) is not e2b.SandboxException or not _is_lifetime_refusal(error):
                    raise
                raise WorkspaceUnavailableError(_refused_message(context, error)) from error

    async def working_dir(self) -> str:
        """The canonical absolute directory commands start in."""
        if self._resolved_working_dir is None:
            result = await self._probe(['pwd', '-P'], 'Could not determine the working directory')
            printed = result.stdout.removesuffix('\n')
            if result.exit_code != 0 or not posixpath.isabs(printed):
                sandbox = await self._sandbox_for_operation()
                raise WorkspaceError(
                    f'Could not determine the working directory of E2B sandbox {sandbox.sandbox_id}: '
                    f'`pwd -P` exited {result.exit_code} and printed {result.stdout!r}.'
                )
            self._resolved_working_dir = printed
        return self._resolved_working_dir

    async def _probe(self, argv: list[str], context: str) -> CommandResult:
        """Run one of the backend's own short commands; `run` already translates SDK failures.

        Its deadline is internal, so a timeout names the operation rather than a command the caller
        never ran; it is still a `WorkspaceTimeoutError` carrying the command's partial output.
        """
        try:
            return await self.run(argv, timeout=_INTERNAL_EXEC_TIMEOUT)
        except WorkspaceTimeoutError as error:
            raise WorkspaceTimeoutError(
                f'{context}: the E2B sandbox did not answer within {_INTERNAL_EXEC_TIMEOUT}s',
                stdout=error.stdout,
                stderr=error.stderr,
            ) from error

    async def _has_setsid(self, sandbox: e2b.AsyncSandbox) -> bool:
        async with self._setsid_lock:
            if self._setsid is None:
                async with self._sdk_errors(sandbox.sandbox_id, 'Could not probe E2B command launcher'):
                    probe = await sandbox.commands.run(
                        'command -v setsid >/dev/null 2>&1',
                        background=True,
                        timeout=_INTERNAL_EXEC_TIMEOUT,
                        user=self._user,
                    )
                    try:
                        result = await probe.wait()
                        self._setsid = result.exit_code == 0
                    except e2b.CommandExitException:
                        self._setsid = False
            return self._setsid

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run a command, killing it on timeout, cancellation, or a failed result read."""
        argv = command_argv(command, shell)
        check_timeout(timeout)
        if self._display is not None:
            await self._display.start()
        return await self._run_argv(argv, env=env or {}, timeout=timeout)

    async def _run_argv(self, argv: list[str], *, env: Mapping[str, str], timeout: float | None) -> CommandResult:
        """Run `argv` without starting the display first. The display's own commands run this way."""
        # `commands.run` takes only a string, which E2B hands to `/bin/bash -l -c`; `shlex.join`
        # keeps each argv element one word, and a `shell=True` string runs under `/bin/sh -c`.
        line = shlex.join(argv)
        # Acquiring the sandbox has its own bound; the timeout is the command's alone.
        sandbox = await self._sandbox_for_operation()
        handle: e2b.AsyncCommandHandle | None = None
        result: e2b.CommandResult | None = None
        # The token is allocated before the start RPC: a lost ACK must not make the
        # remote group undiscoverable. setsid isolates this invocation from other jobs.
        claim = f'/tmp/pydantic-e2b-pgid-{uuid.uuid4().hex}'
        pgid_file = f'{claim}/pgid'
        # Prints a process's start time and then its group id, for the launcher to record and the stop
        # to check: a reused PID belongs to another run. Linux's `/proc` needs no extra package, and E2B
        # sandboxes always have it; the `ps` branch keeps the host-backed test fake working on macOS,
        # under `LC_ALL=C` because a per-command env (`run(env=...)`, or `env` on an attached sandbox)
        # reaches only the launcher. `/proc` is read whole, not by line, because a command name may hold
        # a newline. A process that is gone prints nothing, which never matches a record.
        identify = (
            '_pydantic_e2b_id() { '
            'if [ -r "/proc/$1/stat" ]; then '
            '_s=$(cat "/proc/$1/stat" 2>/dev/null) || return 0; _s=${_s##*) }; set -- $_s; echo "${20} $3"; '
            'else set -- $(LC_ALL=C ps -o lstart= -o pgid= -p "$1" 2>/dev/null); echo "$*"; fi; }; '
        )
        # The launcher and canceller race on one atomic mkdir. A cancelled late launcher
        # exits before user code; if launch wins, the canceller waits for its registration.
        # Keep a cancellation claim when the start ACK is lost so a late RPC stays fenced.
        launch = f'mkdir {claim} 2>/dev/null || exit 143; {identify}echo "$$:$(_pydantic_e2b_id $$)" > {pgid_file}; exec {line}'
        # Probe only custom/attached images: default E2B images include util-linux.
        isolated = await self._has_setsid(sandbox) if self._probe_setsid else True
        launch = f'{"setsid " if isolated else ""}sh -c {shlex.quote(launch)}'
        # Counted as the SDK receives it, so `yes` or a large `cat` stops at the cap instead of
        # growing this process; the SDK calls these from its own event-pump task.
        counter = _OutputCounter()
        try:
            with anyio.move_on_after(timeout), counter.overflow:
                # A lost start ACK must not hide a launched command from the side-channel stop.
                handle = await sandbox.commands.run(
                    launch,
                    background=True,
                    envs={**(self._env or {}), **env},
                    cwd=self._working_dir,
                    timeout=_SDK_STREAM_UNBOUNDED,
                    user=self._user,
                    on_stdout=counter.add,
                    on_stderr=counter.add,
                )
                assert handle is not None
                try:
                    result = await handle.wait()
                except e2b.CommandExitException as exited:
                    # A nonzero exit is a completed result; the SDK's exception carries it.
                    result = exited
            if counter.bytes > _MAX_OUTPUT_BYTES:
                # The SDK builds the handle before its pump delivers any output, so one exists here.
                assert handle is not None
                # Raised inside the `try`, so the stop below kills the command like on a timeout.
                raise WorkspaceOutputLimitError(
                    'E2B command output exceeded the 10 MiB limit; redirect it to a file and read part of it instead',
                    limit=_MAX_OUTPUT_BYTES,
                    stdout=handle.stdout[:_OUTPUT_PREVIEW_CHARS],
                    stderr=handle.stderr[:_OUTPUT_PREVIEW_CHARS],
                )
            if result is None:
                assert timeout is not None
                raise WorkspaceTimeoutError(
                    f'Command timed out after {timeout:g} seconds',
                    stdout=handle.stdout if handle is not None else '',
                    stderr=handle.stderr if handle is not None else '',
                )
            return CommandResult(exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr)
        except BaseException as error:
            # A child task shields the side-channel stop from repeated task cancellation.
            # Allow the winning launcher to publish its PID before bounding a lost start ACK.
            await stop_shielded(
                partial(
                    self._stop_command, sandbox, claim=claim, pgid_file=pgid_file, identify=identify, isolated=isolated
                ),
                grace=12,
            )
            if not isinstance(error, Exception):
                raise
            context = (
                'Command could not run in the E2B sandbox'
                if handle is None
                else 'Could not read the command result (the command may still be running)'
            )
            translated = await self._translate(error, context, None, sandbox.sandbox_id)
            if translated is not error:
                raise translated from error
            raise
        finally:
            # Only a completed start and result proves no late RPC can use this claim.
            if result is not None:
                with anyio.move_on_after(0.5, shield=True):
                    try:
                        await sandbox.files.remove(claim, user=self._user)
                    except Exception:
                        # A leftover claim is a small directory in `/tmp`; it cannot fence a later command.
                        logger.debug('Could not remove E2B stop claim %s', claim, exc_info=True)

    @property
    def display(self) -> Display | None:
        """The sandbox's desktop, or `None` when the sandbox was created without `desktop`."""
        return self._display

    async def _stop_command(
        self, sandbox: e2b.AsyncSandbox, *, claim: str, pgid_file: str, identify: str, isolated: bool
    ) -> None:
        # A new SDK command can run even when the original output stream is blocked.
        script = (
            f'if mkdir {claim} 2>/dev/null; then exit 0; fi; {identify}'
            f'i=0; while [ ! -s {pgid_file} ] && [ "$i" -lt 100 ]; do '
            'sleep 0.1; i=$((i+1)); done; '
            # A registered launcher consumed its claim, so it can go; a claim this stop won stays.
            f'if [ -s {pgid_file} ]; then record=$(cat {pgid_file}); rm -rf {claim}; '
            'p=${record%%:*}; recorded=${record#*:}; current=$(_pydantic_e2b_id "$p"); '
            # The start time alone identifies the process: a leader stop must still reach one that
            # has since moved to its own group. A group stop also needs that group to be the one setsid made.
            '[ "${current% *}" = "${recorded% *}" ] || exit 0; '
            + ('[ "${current##* }" = "$p" ] || exit 0; ' if isolated else '')
            + f'kill -TERM {"-" if isolated else ""}"$p" 2>/dev/null || true; sleep 0.1; '
            + f'kill -KILL {"-" if isolated else ""}"$p" 2>/dev/null || true; fi'
        )
        try:
            stopper = await sandbox.commands.run(
                f'sh -c {shlex.quote(script)}', background=True, timeout=_SDK_STREAM_UNBOUNDED, user=self._user
            )
            await stopper.wait()
        except Exception:
            # A failed control-plane stop must not mask the original failure; the command may
            # still be running, and the sandbox ref stays available for explicit cleanup.
            logger.warning('Could not stop E2B command in sandbox %s', sandbox.sandbox_id, exc_info=True)


class _OutputCounter:
    """The output bytes the SDK has delivered for one command, cancelling `overflow` once they pass the cap."""

    def __init__(self) -> None:
        self.bytes = 0
        self.overflow = anyio.CancelScope()

    def add(self, chunk: str) -> None:
        self.bytes += len(chunk.encode())
        if self.bytes > _MAX_OUTPUT_BYTES:
            self.overflow.cancel()


def _sandboxes(client: e2b.E2B | None) -> type[e2b.AsyncSandbox]:
    """`e2b.AsyncSandbox`, bound to `client`'s connection settings when there is one."""
    return client.AsyncSandbox if client is not None else e2b.AsyncSandbox


_E2B_STATES: Mapping[str, SandboxState] = {
    'running': 'running',
    'paused': 'stopped',
}


def _check_sandbox_id(sandbox_id: str) -> None:
    if not sandbox_id.strip():
        raise ValueError('E2B workspace ref id cannot be empty')


async def kill_sandbox(sandbox_id: str, *, client: e2b.E2B | None = None) -> None:
    """Kill a sandbox by ID without connecting: connecting would resume a paused sandbox and bill it.

    A sandbox that is already gone returns quietly (E2B's kill answers `False`); rejected
    credentials raise `WorkspaceAccessError`, like any other operation.
    """
    require_asyncio(_ASYNCIO_ONLY)
    _check_sandbox_id(sandbox_id)
    try:
        await _sandboxes(client).kill(sandbox_id)
    except e2b.AuthenticationException as error:
        raise _auth_error(error) from error
    except e2b.SandboxException as error:
        if _is_forbidden(error):
            raise _auth_error(error) from error
        raise


async def sandbox_status(sandbox_id: str, *, client: e2b.E2B | None = None) -> SandboxState:
    """Read the live state of an E2B sandbox without waking or attaching to it."""
    require_asyncio(_ASYNCIO_ONLY)
    _check_sandbox_id(sandbox_id)
    try:
        info = await _sandboxes(client).get_info(sandbox_id)
    except e2b.SandboxNotFoundException:
        return 'missing'
    except e2b.AuthenticationException as error:
        raise _auth_error(error) from error
    except e2b.SandboxException as error:
        if _is_forbidden(error):
            raise _auth_error(error) from error
        raise
    return _E2B_STATES.get(str(info.state), 'unknown')


async def sleep_sandbox(sandbox_id: str, *, client: e2b.E2B | None = None) -> None:
    """Pause an E2B sandbox by ID without connecting to it first."""
    require_asyncio(_ASYNCIO_ONLY)
    _check_sandbox_id(sandbox_id)
    try:
        await _sandboxes(client).pause(sandbox_id)
    except e2b.SandboxNotFoundException as error:
        raise WorkspaceGoneError(_unavailable_message(sandbox_id, found=False)) from error
    except e2b.AuthenticationException as error:
        raise _auth_error(error) from error
    except e2b.SandboxException as error:
        if _is_forbidden(error):
            raise _auth_error(error) from error
        raise


async def wake_sandbox(
    sandbox_id: str, *, timeout: int = DEFAULT_SANDBOX_TIMEOUT, client: e2b.E2B | None = None
) -> None:
    """Resume a paused E2B sandbox by ID without running a command."""
    require_asyncio(_ASYNCIO_ONLY)
    _check_sandbox_id(sandbox_id)
    try:
        await _sandboxes(client).connect(sandbox_id, timeout=timeout)
    except e2b.SandboxNotFoundException as error:
        raise WorkspaceGoneError(_unavailable_message(sandbox_id, found=False)) from error
    except e2b.AuthenticationException as error:
        raise _auth_error(error) from error
    except e2b.SandboxException as error:
        if _is_forbidden(error):
            raise _auth_error(error) from error
        if type(error) is e2b.SandboxException and _is_lifetime_refusal(error):
            raise WorkspaceUnavailableError(
                _refused_message(f'Could not wake E2B sandbox {sandbox_id!r}', error)
            ) from error
        raise


async def _is_running(sandbox: e2b.AsyncSandbox) -> bool:
    """Ask E2B's health probe whether the sandbox runs; a probe that fails counts as running.

    Probing only after an error keeps the extra round trip off successful operations, and a
    failed probe leaves the original error to propagate rather than aborting the run on a guess.
    """
    try:
        return await sandbox.is_running()
    except Exception:
        logger.debug('E2B health probe for sandbox %s failed', sandbox.sandbox_id, exc_info=True)
        return True
