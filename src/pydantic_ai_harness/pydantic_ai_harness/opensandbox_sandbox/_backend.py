"""An [OpenSandbox](https://github.com/opensandbox-group/OpenSandbox) sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

Behavior verified 2026-10-29 against the `opensandbox` SDK 1.1.1 and 1.2.0 and `opensandbox-server` 1.2.0, on its
Docker runtime and on Kubernetes with both workload providers (`batchsandbox` and `agent-sandbox`), with execd
1.1.0, 1.1.1 and 1.2.0. Re-check these by running the live tier (see `tests/harness/opensandbox_sandbox`) before
changing how sandboxes are created, attached to, or how commands run and stop:

- A command keeps running when its client goes away, and execd's own `timeout` and interrupt signal only its
  leader; execd starts every command as the leader of a process group of its own.
- execd runs shell text under `bash -c`, or `sh -c` in an image without bash; it reports a program it cannot
  start with no exit code and a signal death as `-1`.
- execd before 1.1.1 strips the newline from every line of output.
- A cancelled `Sandbox.create` leaves the sandbox running. On Kubernetes the server answers a create only once
  the pod runs, which can take longer than the SDK's 30-second request timeout; the sandbox goes on starting.
- A killed sandbox breaks a running command's stream at once, but still reads `Running`, then `Stopping` or
  `Failed`, for up to about two seconds before the server answers 404.
- Errors carry the HTTP status; their codes are prefixed by the runtime (`DOCKER::`, `KUBERNETES::`).
- A sandbox's `timeout` deletes it when it runs out, files included; `renew` sets a new one.
- The SDK runs on asyncio only, and each `Sandbox` holds an HTTP transport bound to the event loop that opened it.

File operations go through execd's file API (`Sandbox.files`). It answers a probe of a missing path with a 404,
drops the connection on a download of a directory, deletes a missing path without error and follows a symlink it
deletes, so the backend probes type and existence before it acts. It also expands `$NAME` in a path, so a path
holding `$`, and the removal of a symlink, go through the shell instead.
"""

from __future__ import annotations as _annotations

import logging
import posixpath
import secrets
import shlex
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from datetime import timedelta
from typing import TypeVar

import anyio
import anyio.lowlevel

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai.workspaces.workspace import _ShellFilesystem  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness._workspace_provider import (
    absolute_path,
    check_env,
    check_provider,
    check_timeout,
    command_argv,
    lifecycle_span,
    require_asyncio,
    run_to_completion,
    running_on_asyncio,
    stop_shielded,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DISPLAY, x11_display

try:
    from opensandbox import Sandbox
    from opensandbox.config import ConnectionConfig
    from opensandbox.exceptions import SandboxApiException, SandboxConnectionException, SandboxException
    from opensandbox.manager import SandboxManager
    from opensandbox.models.execd import ExecutionHandlers, OutputMessage, RunCommandOpts
    from opensandbox.models.filesystem import DirectoryListEntry, EntryInfo, WriteEntry
    from opensandbox.models.sandboxes import CredentialProxyConfig, NetworkPolicy, SandboxFilter, Volume
except ImportError as _import_error:
    raise ImportError('Install `pydantic-ai-harness[opensandbox]` to use OpenSandbox.') from _import_error

__all__ = ('OpenSandboxBackend', 'destroy_sandbox')

PROVIDER = 'opensandbox'

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

_PID_DIR = '/tmp/pydantic-ai'
"""Where each command records its PID for a later stop. The server creates the sandbox, so unlike Docker's there is
no mount of the backend's own to use; `/tmp` is the directory every image can write."""

_WRAPPER = f"""tag=$1
pidfile={_PID_DIR}/$tag.pid
stopped={_PID_DIR}/$tag.stopped
shift
if ! {{ mkdir -p {_PID_DIR} && echo $$ > "$pidfile"; }} 2> /dev/null; then
    echo "cannot write $pidfile, which stops the command on a timeout: {_PID_DIR} must be writable" >&2
    exit 1
fi
if [ -e "$stopped" ]; then
    rm -f "$pidfile" "$stopped"
    exit 143
fi
(exec "$@")
status=$?
rm -f "$pidfile"
exit "$status"
"""
"""Runs as `sh -c WRAPPER sh <tag> <argv...>`: records its PID so a second command can stop it, then runs the argv.

`DockerContainerBackend`'s wrapper, without the markers `docker exec` needs. A subshell `exec` runs the program
itself and exits 127 when it is missing, 126 when it cannot run, and 128 plus the signal number when a signal
ends it, as a shell reports them.
"""

_STOP = f"""pidfile={_PID_DIR}/$1.pid
stopped={_PID_DIR}/$1.stopped
mkdir -p {_PID_DIR} && : > "$stopped"
read -r pid 2> /dev/null < "$pidfile" || exit 0
[ -n "$pid" ] || exit 0
kill -KILL "-$pid" "$pid" 2> /dev/null
rm -f "$pidfile" "$stopped"
exit 0"""
"""Kills the command recorded under the tag `$1` and its process group, as `DockerContainerBackend`'s stop does.

The `.stopped` marker it leaves first fences a command whose start the stop overtook: whichever of the two
comes second sees the other's file.
"""

_STOP_TIMEOUT = 2.0
"""Bounds how late a stopped command's timeout or cancellation is raised when the server stops answering."""

_CREATE_READY_TIMEOUT = timedelta(seconds=120)
"""How long a new sandbox may take to answer after the server created it, image pull included."""

_GONE_STATES = frozenset({'Stopping', 'Deleting', 'Terminated', 'Failed'})
_GONE_SETTLE = 2.0
"""How long a broken command waits for the server to stop reporting a killed sandbox as running."""
_GONE_POLL_INTERVAL = 0.1

_CREATE_TAG = 'pydantic-ai-create'
"""Metadata key a new sandbox is tagged with, to find it when its create response is lost."""

NETWORK_POLICY_CONFLICT = (
    'pass `network_policy` or `allow_internet_access=False`, not both: '
    "`allow_internet_access=False` is `NetworkPolicy(defaultAction='deny')`"
)

_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_CHARS = 64 * 1024
_ASYNCIO_ONLY = 'OpenSandbox needs the asyncio event loop: the OpenSandbox SDK runs its calls on asyncio tasks.'


def _unavailable(sandbox_id: str) -> WorkspaceUnavailableError:
    return WorkspaceUnavailableError(
        f'The OpenSandbox sandbox {sandbox_id!r} no longer exists: it was killed or its `sandbox_timeout` ran out. '
        "Pass `workspace='new'` to start a fresh sandbox."
    )


def _connection_config(connection: ConnectionConfig | None) -> ConnectionConfig:
    """Return `connection`, or one read from the environment that keeps an `https://` domain on every request.

    The SDK applies the scheme in `OPEN_SANDBOX_DOMAIN` to the management API only; command and file requests use
    `ConnectionConfig.protocol`, which defaults to `http`. A `connection` the caller passes is used as given.
    """
    if connection is not None:
        return connection
    config = ConnectionConfig()
    if config.get_base_url().startswith('https://'):
        return ConnectionConfig(protocol='https')
    return config


@contextmanager
def _api_errors(context: str) -> Generator[None]:
    """Translate permanent API refusals; leave transient SDK failures unchanged."""
    try:
        yield
    except SandboxApiException as error:
        if error.status_code in (401, 403):
            # The code alone keeps any credential out of the error.
            raise WorkspaceUnavailableError(
                f'{context}: OpenSandbox rejected the API key ({error.error.code}).'
            ) from error
        if error.status_code in (400, 404, 422):
            raise WorkspaceUnavailableError(f'{context}: {error}') from error
        raise


_UMASK_MODE = 0
"""The mode that has execd leave a directory it creates as `mkdir` would, `777` under the sandbox's umask."""

_PATH_ERRORS: tuple[tuple[str, type[OSError]], ...] = (
    ('permission denied', PermissionError),
    ('not a directory', NotADirectoryError),
    ('is a directory', IsADirectoryError),
)
"""The errno text execd puts in a 500's message for a path it could not use, and the builtin error each means."""


@contextmanager
def _file_errors(context: str, path: str) -> Generator[None]:
    """Translate execd's file API errors: a missing path and a path-level 500 are the builtin file errors.

    Every other refusal, an authentication failure included, goes through `_api_errors`.
    """
    with _api_errors(context):
        try:
            yield
        except SandboxApiException as error:
            if error.status_code == 404 and error.error.code == 'FILE_NOT_FOUND':
                raise FileNotFoundError(path) from error
            if error.status_code == 500:
                message = str(error).lower()
                for marker, builtin in _PATH_ERRORS:
                    if marker in message:
                        raise builtin(f'{context}: {error}') from error
            raise


class _ShellOnly(Exception):
    """A file operation execd's file API would get wrong, which runs as shell commands instead."""


def _native_path(path: str) -> str:
    """Return `path` for execd's file API, or raise `_ShellOnly` when execd would not take it literally.

    execd expands `$NAME` and `${NAME}` in every path it is given (before 1.2, `$1`, `$$` and the like too), so
    a literal `$` could make it act on a path other than the one `Workspace` checked; such operations run as
    shell commands instead, which take the path as written.
    """
    if '$' in path:
        raise _ShellOnly(path)
    return path


async def destroy_sandbox(sandbox_id: str, connection: ConnectionConfig | None = None) -> None:
    """Kill a sandbox by ID without connecting to it; one that is already gone returns quietly."""
    require_asyncio(_ASYNCIO_ONLY)
    manager = await SandboxManager.create(connection_config=_connection_config(connection))
    try:
        with _api_errors(f'Could not destroy OpenSandbox sandbox {sandbox_id!r}'):
            try:
                await manager.kill_sandbox(sandbox_id)
            except SandboxApiException as error:
                if error.status_code == 404:
                    return
                raise
    finally:
        await manager.close()


class OpenSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsDisplay):
    """Run commands in an [OpenSandbox](https://open-sandbox.ai) sandbox, created on first use.

    Built with `image`, the first operation creates a sandbox from it; built with `ref`, it attaches to that
    sandbox and raises [`WorkspaceUnavailableError`][pydantic_ai.workspaces.WorkspaceUnavailableError] if it is
    gone. The backend never kills the sandbox: call
    [`OpenSandbox.destroy`][pydantic_ai_harness.opensandbox_sandbox.OpenSandbox.destroy] with its ref.

    The image needs a POSIX `sh` and the usual file utilities. File operations go through execd's file API
    (`Sandbox.files`), resolving symlinks with a shell command; a path holding `$`, which execd would expand, and
    the removal of a symlink run through the shell. The OpenSandbox SDK runs on asyncio only, so under Trio every
    operation raises `UserError`.

    Args:
        image: The image for a new sandbox. Pass it or `ref`, not both.
        ref: A `WorkspaceRef(provider='opensandbox', id=<sandbox id>)` to attach to instead of creating one.
        connection: The `opensandbox.config.ConnectionConfig` for the server; `None` reads `OPEN_SANDBOX_DOMAIN`
            and `OPEN_SANDBOX_API_KEY`. A transport you pass in it is yours to close.
        working_dir: Absolute directory commands start in and relative paths resolve against, created on first
            use if missing; `None` uses the image's own.
        env: Environment variables every command gets; the per-call `env` goes on top. Nothing is read from the host.
        resource: Resource limits for a new sandbox, such as `{'cpu': '500m', 'memory': '1Gi'}`; `None` keeps the
            SDK's default of one CPU and 2 GiB.
        allow_internet_access: Whether a new sandbox keeps the server's network policy. `False` requests deny-all
            egress; blocking direct IP connections requires the server's `dns+nft` egress mode. Ignored on attach.
            Leave it `True` when you pass `network_policy`.
        network_policy: The SDK's `NetworkPolicy` for a new sandbox, passed to `Sandbox.create` unchanged.
            Ignored on attach.
        credential_proxy: The SDK's `CredentialProxyConfig` for a new sandbox, passed to `Sandbox.create`
            unchanged. `CredentialProxyConfig(enabled=True)` has the server add the tokens in the sandbox's
            `credential_vault` to matching requests as they leave the sandbox. Ignored on attach.
        volumes: The SDK's `Volume` mounts for a new sandbox, passed to `Sandbox.create` unchanged. Ignored on
            attach.
        secure_access: Ask the server to turn on Secure Access for a new sandbox, so its ingress gateway and
            proxy require the sandbox's token. Requires Kubernetes with an ingress gateway; Docker rejects `True`.
            Ignored on attach.
        sandbox_timeout: Seconds a sandbox may go unused before the server deletes it, files included. Every
            operation renews it as it starts, so a single command must finish within it. `None` keeps it until it
            is destroyed.
        desktop: Whether the sandbox has a display for
            [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for 1280x800, or its
            `(width, height)`. The first use installs the programs it needs with `apt-get` when the image's user is
            root; passwordless `sudo` works only where the server allows it. No port or endpoint is opened for it.
    """

    def __init__(
        self,
        *,
        image: str | None = None,
        ref: WorkspaceRef | None = None,
        connection: ConnectionConfig | None = None,
        working_dir: str | None = '/workspace',
        env: Mapping[str, str] | None = None,
        resource: Mapping[str, str] | None = None,
        allow_internet_access: bool = True,
        network_policy: NetworkPolicy | None = None,
        credential_proxy: CredentialProxyConfig | None = None,
        volumes: list[Volume] | None = None,
        secure_access: bool = False,
        sandbox_timeout: int | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> None:
        if (image is None) == (ref is None):
            raise ValueError('pass exactly one of `image`, to create a sandbox, or `ref`, to attach to one')
        if ref is not None:
            check_provider(ref, PROVIDER)
        if working_dir is not None and not posixpath.isabs(working_dir):
            raise ValueError(f'working_dir must be an absolute path in the sandbox, got {working_dir!r}')
        if sandbox_timeout is not None and (type(sandbox_timeout) is not int or sandbox_timeout < 1):
            raise ValueError(f'sandbox_timeout must be an integer of at least 1 or None, got {sandbox_timeout!r}')
        if network_policy is not None and not allow_internet_access:
            raise ValueError(NETWORK_POLICY_CONFLICT)
        check_env(env)
        self._image = image
        self._ref = ref
        self._connection = connection
        self._working_dir = working_dir
        self._resource = dict(resource) if resource is not None else None
        if network_policy is None and not allow_internet_access:
            network_policy = NetworkPolicy(defaultAction='deny')
        self._network_policy = network_policy
        self._credential_proxy = credential_proxy
        self._volumes = list(volumes) if volumes is not None else None
        self._secure_access = secure_access
        self._sandbox_timeout = sandbox_timeout
        self._sandbox: Sandbox | None = None
        self._resolved_working_dir: str | None = None
        self._new_file_mode: int | None = None
        self._lock = anyio.Lock()
        self._operations = 0
        self._close_after_operation = False
        self._close_requested = False
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'OpenSandbox sandbox {self._ref.id if self._ref else "(not created)"}',
        )
        self._env = {**({'DISPLAY': DISPLAY} if self._display else {}), **(env or {})}

    @property
    def display(self) -> Display | None:
        """The sandbox's desktop, when created with `desktop=True`."""
        return self._display

    @property
    def ref(self) -> WorkspaceRef | None:
        """`WorkspaceRef(provider='opensandbox', id=<sandbox id>)`, or `None` before a sandbox has been created."""
        return self._ref

    async def read_bytes(self, path: str) -> bytes:
        """Read a file as bytes through execd's download endpoint, following symlinks."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> bytes:
            info = await self._info(sandbox, path)
            if info is None:
                raise FileNotFoundError(path)
            if info.entry_type == 'directory':
                # execd drops the connection on a download of a directory.
                raise IsADirectoryError(path)
            if info.entry_type != 'file':
                # A FIFO without a writer would block execd's read.
                raise OSError(f'not a regular file: {path}')
            with _file_errors(f'read {path}', path):
                return await sandbox.files.read_bytes(path)

        return await self._files(path, native, lambda shell: shell.read_bytes(path))

    async def write_bytes(self, path: str, data: bytes) -> None:
        """Write bytes, creating missing parents, writing through a leaf symlink, keeping an existing file's mode."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> None:
            target = _native_path(await Workspace(self).realpath(path))
            parent = posixpath.dirname(target)
            parent_info = await self._info(sandbox, parent)
            if parent_info is None:
                with _file_errors(f'create parent directories for {path}', parent):
                    await sandbox.files.create_directories([WriteEntry(path=parent, mode=_UMASK_MODE)])
            elif parent_info.entry_type != 'directory':
                raise NotADirectoryError(parent)
            info = await self._info(sandbox, target)
            if info is None:
                mode = await self._file_mode()
            elif info.entry_type == 'directory':
                raise IsADirectoryError(path)
            elif info.entry_type != 'file':
                # execd would wait on a FIFO without a reader, even after the client gives up.
                raise OSError(f'not a regular file: {path}')
            else:
                # execd sets the mode it is given, so an existing file's is passed back, `0` included: execd
                # leaves the mode alone for `0`.
                mode = info.mode
            with _file_errors(f'write {path}', path):
                await sandbox.files.write_file(path=target, data=data, mode=mode)

        await self._files(path, native, lambda shell: shell.write_bytes(path, data))

    async def stat(self, path: str) -> FileEntry:
        """Return a `FileEntry` for `path`, following symlinks as the local backend does."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> FileEntry:
            info = await self._info(sandbox, path)
            if info is None:
                raise FileNotFoundError(path)
            return FileEntry(
                name=posixpath.basename(path),
                path=path,
                is_dir=info.entry_type == 'directory',
                size=None if info.entry_type == 'directory' else info.size,
            )

        return await self._files(path, native, lambda shell: shell.stat(path))

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        """List a directory; execd refuses a directory reached through a symlink, so resolve first."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> Sequence[FileEntry]:
            target = await Workspace(self).realpath(path)
            info = await self._info(sandbox, target)
            if info is None:
                raise FileNotFoundError(path)
            if info.entry_type != 'directory':
                raise NotADirectoryError(path)
            with _file_errors(f'list {path}', path):
                entries = await sandbox.files.list_directory(DirectoryListEntry(path=target, depth=1))
            ordered = sorted(entries, key=lambda entry: entry.path)
            return [await self._child_entry(sandbox, path, entry) for entry in ordered]

        return await self._files(path, native, lambda shell: shell.list_dir(path))

    async def _child_entry(self, sandbox: Sandbox, directory: str, entry: EntryInfo) -> FileEntry:
        """The `FileEntry` for a listed child, following a symlink for type and size as the local backend does."""
        name = posixpath.basename(entry.path)
        path = posixpath.join(directory, name)
        if entry.entry_type == 'symlink':
            target = await self._info(sandbox, path)
            if target is None:
                # A broken link is a file of unknown size.
                return FileEntry(name=name, path=path, is_dir=False, size=None)
            entry = target
        is_dir = entry.entry_type == 'directory'
        return FileEntry(name=name, path=path, is_dir=is_dir, size=None if is_dir else entry.size)

    async def make_dir(self, path: str) -> None:
        """Create a directory and any missing parents; an existing directory is fine, an existing file is not."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> None:
            parent = posixpath.dirname(path)
            parent_info = await self._info(sandbox, parent)
            if parent_info is not None and parent_info.entry_type != 'directory':
                raise NotADirectoryError(parent)
            info = await self._info(sandbox, path)
            if info is not None:
                if info.entry_type == 'directory':
                    return
                raise FileExistsError(path)
            with _file_errors(f'create directory {path}', path):
                await sandbox.files.create_directories([WriteEntry(path=path, mode=_UMASK_MODE)])

        await self._files(path, native, lambda shell: shell.make_dir(path))

    async def remove(self, path: str) -> None:
        """Remove a file, symlink (the link itself, not its target), FIFO, or directory tree; missing refuses."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> None:
            working_dir = await self.working_dir()
            resolved_parent = await Workspace(self).realpath(posixpath.dirname(path))
            target = posixpath.join(resolved_parent, posixpath.basename(path))
            if working_dir == target or working_dir.startswith(target.rstrip('/') + '/'):
                raise ValueError('cannot remove the workspace root or its ancestor')
            entry = await self._entry(sandbox, target)
            if entry is None:
                # execd deletes a missing path without error, so probe first to keep the typed error.
                raise FileNotFoundError(path)
            if entry.entry_type == 'symlink':
                # execd's file delete follows a link: it refuses one to a directory and keeps a broken one.
                raise _ShellOnly
            with _file_errors(f'remove {path}', path):
                if entry.entry_type == 'directory':
                    await sandbox.files.delete_directories([target])
                else:
                    await sandbox.files.delete_files([target])

        await self._files(path, native, lambda shell: shell.remove(path))

    async def exists(self, path: str) -> bool:
        """Whether `path`, or the target of a symlink at `path`, exists."""
        absolute_path('path', path)

        async def native(sandbox: Sandbox) -> bool:
            try:
                return await self._info(sandbox, path) is not None
            except OSError:
                # Such as a path under a file, as `os.path.exists` reports it.
                return False

        return await self._files(path, native, lambda shell: shell.exists(path))

    async def _files(
        self,
        path: str,
        native: Callable[[Sandbox], Awaitable[_T]],
        shell: Callable[[_ShellFilesystem], Awaitable[_T]],
    ) -> _T:
        """Run a file operation on `path` with execd's file API, or as shell commands where execd can't.

        `native` raises `_ShellOnly` for a path that only symlink resolution reveals to hold `$`, or an entry
        execd's API would mishandle.
        """
        async with self._operation():
            sandbox = await self._acquire()
            try:
                _native_path(path)
                return await native(sandbox)
            except _ShellOnly:
                return await shell(_ShellFilesystem(self))
            except SandboxException as error:
                raise await self._translate(sandbox, error) from error

    async def _file_mode(self) -> int:
        """The mode for a new file: `666` under the sandbox's umask, as the shell creates one; probed once.

        execd creates a file executable and then sets the mode it is given, so the umask has to be asked for.
        """
        if self._new_file_mode is None:
            result = await self._run_argv(['sh', '-c', 'umask'], env={}, timeout=None)
            umask = int(result.stdout.strip(), 8)
            # execd takes the octal digits written as a decimal integer.
            self._new_file_mode = int(f'{0o666 & ~umask:o}')
        return self._new_file_mode

    async def _entry(self, sandbox: Sandbox, path: str) -> EntryInfo | None:
        """`get_file_info` on exactly `path`, which does not follow symlinks; `None` when missing."""
        try:
            with _file_errors(f'inspect {path}', path):
                entries = await sandbox.files.get_file_info([_native_path(path)])
        except FileNotFoundError:
            return None
        return entries[path]

    async def _info(self, sandbox: Sandbox, path: str) -> EntryInfo | None:
        """Probe `path`, following a leaf symlink; `None` when it or its target is missing."""
        info = await self._entry(sandbox, path)
        if info is not None and info.entry_type == 'symlink':
            return await self._entry(sandbox, await Workspace(self).realpath(path))
        return info

    async def get_sandbox(self) -> Sandbox:
        """The `opensandbox.Sandbox`, for features the workspace API does not cover.

        On a backend with no sandbox yet this creates one, or attaches to the one `ref` names, just like the
        first operation. It shares the backend's transport, so it stops working once the backend closes: at
        `aclose()`, and, for a backend `OpenSandbox` built that no run owns, after each operation.
        """
        # Not an operation: a backend that closes after each operation would close the handle it returns.
        require_asyncio(_ASYNCIO_ONLY)
        return await self._acquire()

    async def working_dir(self) -> str:
        async with self._operation():
            await self._acquire()
            assert self._resolved_working_dir is not None
            return self._resolved_working_dir

    async def aclose(self) -> None:
        """Close the HTTP transport the SDK opened; the sandbox keeps running.

        The transport belongs to the event loop that opened it, so a backend used from another loop must be
        closed first; a later operation attaches again by `ref`. An operation in flight keeps it open until the
        last one ends. `OpenSandbox` calls this when the run that used the backend ends.
        """
        if not running_on_asyncio():
            # Every operation refuses Trio, so there is no transport to close.
            return

        async def close() -> None:
            # Check and detach together: an operation may start before this task gets the lock.
            async with self._lock:
                if self._operations:
                    self._close_requested = True
                    return
                sandbox, self._sandbox = self._sandbox, None
            if sandbox is not None:
                await sandbox.close()

        await run_to_completion(close)

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None]:
        require_asyncio(_ASYNCIO_ONLY)
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            if self._operations == 0:
                close, self._close_requested = self._close_after_operation or self._close_requested, False
                if close and self._sandbox is not None:
                    # Detached before any await, so an operation starting meanwhile attaches on its own.
                    sandbox, self._sandbox = self._sandbox, None
                    await run_to_completion(sandbox.close)

    async def _pydantic_ai_start(self) -> None:
        """Get the sandbox ready before a traced workspace call opens its span, so startup is timed apart."""
        if self._sandbox is None or self._resolved_working_dir is None:
            require_asyncio(_ASYNCIO_ONLY)
            # Not an operation: a backend that closes after each one would close what it just acquired. Skipped
            # once ready, as acquiring then renews the idle timeout, which the call itself does.
            await self._acquire()

    async def _acquire(self) -> Sandbox:
        """Create or attach once, however many first operations race; renew an idle timeout on the way."""
        async with self._lock:
            sandbox = self._sandbox
            if sandbox is None:
                with lifecycle_span(self, 'opensandbox', attach=self._ref is not None):
                    sandbox = await self._create() if self._ref is None else await self._attach(self._ref.id)
                    self._sandbox = sandbox
                    if self._resolved_working_dir is None:
                        self._resolved_working_dir = await self._enter_working_dir(sandbox)
            elif self._sandbox_timeout is not None:
                # The server only has an expiry time, so each operation moves it a full timeout away.
                await self._renew(sandbox)
            if self._resolved_working_dir is None:
                self._resolved_working_dir = await self._enter_working_dir(sandbox)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return sandbox

    async def _create(self) -> Sandbox:
        assert self._image is not None
        image = self._image
        timeout = None if self._sandbox_timeout is None else timedelta(seconds=self._sandbox_timeout)
        # The server takes no ID from the client, so a tag finds the sandbox if the create response is lost.
        tag = secrets.token_hex(16)

        async def create() -> Sandbox:
            # Recorded here, inside the task a cancelled caller waits for, so the sandbox, or the ref of one whose
            # create failed, is kept even when that caller then raises its cancellation instead of the outcome.
            try:
                with _api_errors(f'Could not create an OpenSandbox sandbox from {image!r}'):
                    sandbox = await Sandbox.create(
                        image,
                        timeout=timeout,
                        ready_timeout=_CREATE_READY_TIMEOUT,
                        resource=self._resource,
                        network_policy=self._network_policy,
                        credential_proxy=self._credential_proxy,
                        volumes=self._volumes,
                        secure_access=self._secure_access,
                        metadata={_CREATE_TAG: tag},
                        connection_config=_connection_config(self._connection),
                    )
            except SandboxException:
                await self._find_created(tag)
                raise
            self._sandbox = sandbox
            self._ref = WorkspaceRef(provider=PROVIDER, id=sandbox.id)
            # Logged at creation, so the sandbox can be found whatever ends the run before its ref is stored.
            logger.info('Created OpenSandbox sandbox %s', sandbox.id)
            return sandbox

        # A cancelled create leaves the sandbox running, so it finishes and is recorded first.
        return await run_to_completion(create)

    async def _find_created(self, tag: str) -> None:
        """Record the ref of a sandbox whose create failed after the server made it, so it can be destroyed.

        The original error still propagates: another operation on this backend then attaches instead of creating
        another sandbox. Recovery here does not journal the ref for a fresh activity or process. A failed lookup
        leaves the original error alone.
        """
        try:
            manager = await SandboxManager.create(connection_config=_connection_config(self._connection))
            try:
                found = await manager.list_sandbox_infos(SandboxFilter(metadata={_CREATE_TAG: tag}))
            finally:
                await manager.close()
        except Exception:
            logger.warning('Could not look up the OpenSandbox sandbox a failed create may have left', exc_info=True)
            return
        for info in found.sandbox_infos:
            # The SDK kills a sandbox whose create failed after the server answered, such as one that never
            # became ready; by the time its error arrives here, the server reports that sandbox as going.
            if info.status.state in _GONE_STATES:
                continue
            self._ref = WorkspaceRef(provider=PROVIDER, id=info.id)
            logger.info('Created OpenSandbox sandbox %s, but its create failed: %s', info.id, info.status.state)

    async def _attach(self, sandbox_id: str) -> Sandbox:
        with _api_errors(f'Could not attach to OpenSandbox sandbox {sandbox_id!r}'):
            try:
                sandbox = await Sandbox.connect(sandbox_id, connection_config=_connection_config(self._connection))
            except SandboxApiException as error:
                if error.status_code == 404:
                    raise _unavailable(sandbox_id) from error
                raise
        try:
            # A killed sandbox still answers for a few seconds while the runtime deletes it.
            if (await sandbox.get_info()).status.state in _GONE_STATES:
                raise _unavailable(sandbox_id)
            if self._sandbox_timeout is not None:
                await self._renew(sandbox)
        except BaseException:
            await sandbox.close()
            raise
        return sandbox

    async def _renew(self, sandbox: Sandbox) -> None:
        assert self._sandbox_timeout is not None
        try:
            await sandbox.renew(timedelta(seconds=self._sandbox_timeout))
        except SandboxApiException as error:
            # A sandbox whose timeout ran out between operations.
            if error.status_code == 404:
                raise _unavailable(sandbox.id) from error
            raise

    async def _enter_working_dir(self, sandbox: Sandbox) -> str:
        if self._working_dir is None:
            # No `cwd`: execd then starts the command in the image's working directory.
            result = await self._exec(sandbox, ['pwd', '-P'], {}, None, None)
        else:
            script = 'mkdir -p "$1" && cd "$1" && pwd -P'
            result = await self._exec(sandbox, ['sh', '-c', script, 'sh', self._working_dir], {}, None, '/')
        if result.exit_code == 0 and not result.stdout.endswith('\n'):
            raise WorkspaceUnavailableError(
                f'OpenSandbox sandbox {sandbox.id} runs an execd older than 1.1.1, which drops the line breaks from '
                "command output; set the server's `execd_image` to 1.1.1 or later."
            )
        printed = result.stdout.removesuffix('\n')
        if result.exit_code != 0 or not posixpath.isabs(printed):
            raise WorkspaceError(
                f'Could not create or enter the working directory of OpenSandbox sandbox {sandbox.id}: '
                f'exit code {result.exit_code}: {result.stderr.strip() or result.stdout!r}'
            )
        return printed

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        check_timeout(timeout)
        argv = command_argv(command, shell)
        check_env(env)
        if self._display is not None:
            # Started first, so a program the command opens shows on the screen.
            await self._display.start()
        return await self._run_argv(argv, env=env or {}, timeout=timeout)

    async def _run_argv(self, argv: list[str], *, env: Mapping[str, str], timeout: float | None) -> CommandResult:
        """Run `argv` without starting the display, as the display's own commands do."""
        async with self._operation():
            # The first command also creates the sandbox, which the command's timeout does not bound.
            sandbox = await self._acquire()
            assert self._resolved_working_dir is not None
            return await self._exec(sandbox, argv, {**self._env, **env}, timeout, self._resolved_working_dir)

    async def _exec(
        self, sandbox: Sandbox, argv: list[str], env: Mapping[str, str], timeout: float | None, cwd: str | None
    ) -> CommandResult:
        tag = secrets.token_hex(8)
        stdout: list[str] = []
        stderr: list[str] = []
        size = 0
        overflow = anyio.CancelScope()

        def collect(into: list[str]):
            async def handler(message: OutputMessage) -> None:
                nonlocal size
                into.append(message.text)
                size += len(message.text.encode())
                if size > _MAX_OUTPUT_BYTES:
                    overflow.cancel()

            return handler

        # Shell text rather than the SDK's argv form, which execd before 1.2 refuses; `shlex.join` keeps every
        # element one word.
        line = shlex.join(['sh', '-c', _WRAPPER, 'sh', tag, *argv])
        execution = None
        try:
            with anyio.move_on_after(timeout), overflow:
                execution = await sandbox.commands.run(
                    line,
                    opts=RunCommandOpts(working_directory=cwd, envs=dict(env) or None),
                    handlers=ExecutionHandlers(on_stdout=collect(stdout), on_stderr=collect(stderr)),
                )
        except BaseException as error:
            await self._stop(sandbox, tag)
            if isinstance(error, SandboxException):
                raise await self._translate(sandbox, error) from error
            raise
        if execution is None:
            await self._stop(sandbox, tag)
            if overflow.cancel_called:
                raise WorkspaceOutputLimitError(
                    "OpenSandbox workspace output exceeded its 10 MiB safety limit; redirect the command's output to a "
                    'file and read part of it instead',
                    limit=_MAX_OUTPUT_BYTES,
                    stdout=''.join(stdout)[:_OUTPUT_PREVIEW_CHARS],
                    stderr=''.join(stderr)[:_OUTPUT_PREVIEW_CHARS],
                )
            assert timeout is not None
            raise WorkspaceTimeoutError(
                f'Command timed out after {timeout:g} seconds', stdout=''.join(stdout), stderr=''.join(stderr)
            )
        if execution.exit_code is None or execution.exit_code < 0:
            # The wrapper exits with its command's status; only a dying sandbox kills the wrapper itself.
            await self._raise_if_gone(sandbox)
            raise WorkspaceError(f'OpenSandbox could not run the command: {execution.error}')
        return CommandResult(exit_code=execution.exit_code, stdout=''.join(stdout), stderr=''.join(stderr))

    async def _stop(self, sandbox: Sandbox, tag: str) -> None:
        # The command outlives its stream, and execd would signal only the wrapper, so a second command stops it.
        async def stop() -> None:
            await sandbox.commands.run(
                shlex.join(['sh', '-c', _STOP, 'sh', tag]), opts=RunCommandOpts(working_directory='/')
            )

        await stop_shielded(stop, grace=_STOP_TIMEOUT)

    async def _translate(self, sandbox: Sandbox, error: SandboxException) -> Exception:
        """A gone sandbox is unavailable and a request execd refused is the command's error; the rest stays transient."""
        try:
            # Only a broken stream waits for the server to catch up with a kill.
            await self._raise_if_gone(
                sandbox, settle=_GONE_SETTLE if isinstance(error, SandboxConnectionException) else 0
            )
        except WorkspaceUnavailableError as gone:
            return gone
        if isinstance(error, SandboxApiException) and error.status_code == 400:
            # execd validates the request, such as a working directory a command has since deleted: the sandbox
            # is fine, so this is the command's error.
            return WorkspaceError(f'OpenSandbox refused the command: {error}')
        return error

    async def _raise_if_gone(self, sandbox: Sandbox, *, settle: float = _GONE_SETTLE) -> None:
        """Raise `WorkspaceUnavailableError` if the sandbox is gone or going.

        A killed sandbox breaks the command stream before the server stops reporting it as running, so a running
        sandbox is asked again for up to `settle` seconds before the failure is taken as transient.
        """
        # Not `move_on_after`: with no settle time the sandbox must still be asked once.
        deadline = time.monotonic() + settle
        while True:
            try:
                info = await sandbox.get_info()
            except SandboxApiException as error:
                if error.status_code == 404:
                    raise _unavailable(sandbox.id) from error
                return
            except SandboxConnectionException:
                return
            if info.status.state in _GONE_STATES:
                raise _unavailable(sandbox.id)
            if time.monotonic() >= deadline:
                return
            await anyio.sleep(_GONE_POLL_INTERVAL)
