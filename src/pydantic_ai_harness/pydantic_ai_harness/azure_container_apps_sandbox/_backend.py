"""An Azure Container Apps sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK behavior read 2026-12-17 from the source of `azure-containerapps-sandbox` 1.0.0b2
(https://pypi.org/project/azure-containerapps-sandbox/), API version `2026-09-01-preview`, and checked on 2026-12-17
and 2026-12-18 against a live sandbox group in swedencentral, where `WorkspaceBackendSuite` passes except for two
rules that skip there (root bypasses file permissions, and the backend has no `SupportsRealpath`). Re-check a point
there before relying on it, and record the date:

- `SandboxGroupClient.create_sandbox` returns on the service's HTTP 201, before the sandbox runs. A sandbox starts
  from exactly one of a public image (`disk`, `'ubuntu'` by default), a private one (`disk_id`), or a snapshot
  (`snapshot_id`), and suspends after `auto_suspend_seconds` without use, keeping its disk (`'Disk'`) or its disk
  and memory (`'Memory'`).
- `SandboxClient.ensure_running` resumes a suspended sandbox and polls until it runs, within its own `timeout`; it
  raises `RuntimeError` for a sandbox that is being deleted, has failed, or is administratively disabled.
- `SandboxClient.exec(command, working_directory=)` runs a shell command line and answers with its exit code, stdout
  and stderr as text once it exits. It takes no timeout, environment, or stdin, and nothing can cancel it, so commands
  here run detached and are stopped with a second `exec` (see `AzureContainerAppsSandboxBackend.run`).
- The file API (`read_file`, `write_file`, `stat_file`, `list_files`, `delete_file`, `mkdir`) moves bytes.
  `stat_file` and `list_files` describe a symlink itself (`is_symbolic_link`, `symbolic_link_target`), not what it
  points to, and their `mode` holds the permission bits only: a FIFO or a device reads as a regular file, size 0.
  `read_file` on a FIFO waits for a writer. `write_file` on one ends with the service dropping the connection, which
  the SDK raises as `ServiceRequestError`, so a failed write asks the shell whether the path is a regular file.
- `write_file` refuses a path whose last component is a symlink, dangling or not, with HTTP 400 "too many levels of
  symbolic links", so a write through a link is retried on the path the shell resolves.
- Every call maps HTTP 401 and 403 to `ClientAuthenticationError` and 404 to `ResourceNotFoundError`, both
  `HttpResponseError` subclasses from `azure-core`; other statuses arrive as `HttpResponseError` with `status_code`.
- The SDK runs on asyncio only: its transport is aiohttp and `ensure_running` uses `asyncio.timeout`.

Observed on the live group, not in the source: on the `ubuntu` image, `exec` runs as `root` (`id -u` prints 0), and
the file API has root's access too (`read_file` returns a file whose mode is 000).
"""

from __future__ import annotations

import base64
import io
import logging
import os
import posixpath
import shlex
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Literal, TypeVar

import anyio
import anyio.lowlevel

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    EXEC_SCRIPT,
    absolute_path,
    check_env,
    check_provider,
    check_timeout,
    command_argv,
    command_deadline,
    require_asyncio,
    run_to_completion,
    running_on_asyncio,
    safe_credential_reason,
    stop_shielded,
)

if TYPE_CHECKING:
    from azure.containerapps.sandbox.models import ExecResult, FileInfo

    from pydantic_ai.workspaces import WorkspaceCommand

__all__ = ('AzureContainerAppsSandboxBackend',)

try:
    from azure.containerapps.sandbox import endpoint_for_region
    from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient
    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceNotFoundError,
        ServiceRequestError,
    )
    from azure.identity.aio import DefaultAzureCredential
except ImportError as _import_error:
    raise ImportError(
        'Install `pydantic-ai-harness[azure-container-apps-sandbox]` (Python 3.13 or later) to use '
        'AzureContainerAppsSandbox.'
    ) from _import_error

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

PROVIDER = 'azure-container-apps'

AutoSuspendMode = Literal['Memory', 'Disk']
"""What a suspended sandbox keeps: its disk and memory, or its disk alone."""

DEFAULT_DISK = 'ubuntu'
DEFAULT_CPU = '1000m'
DEFAULT_MEMORY = '2048Mi'
DEFAULT_AUTO_SUSPEND_SECONDS = 300

# The environment a capability or backend without `client=` reads its sandbox group from.
ENV_SUBSCRIPTION_ID = 'AZURE_SUBSCRIPTION_ID'
ENV_RESOURCE_GROUP = 'AZURE_RESOURCE_GROUP'
ENV_SANDBOX_GROUP = 'AZURE_CONTAINERAPPS_SANDBOX_GROUP'
ENV_REGION = 'AZURE_CONTAINERAPPS_SANDBOX_REGION'
ENV_ENDPOINT = 'AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT'

_ROLE = 'Container Apps SandboxGroup Data Owner'
_ASYNCIO_ONLY = 'AzureContainerAppsSandbox needs the asyncio event loop: the Azure SDK runs every request on asyncio.'

# Bounds creating a sandbox, and resuming it until it runs.
_LIFECYCLE_TIMEOUT = 300
# Each `exec` the backend makes is short: a deadline on its response keeps a lost one from hanging the run.
_REQUEST_TIMEOUT = 60
# How long one poll waits in the sandbox for a command to exit before answering that it still runs.
_WAIT_SECONDS = 10
# Stopping a command is one `exec`, which waits up to 5 seconds for the command to have recorded its process.
_STOP_GRACE = 15
_TEARDOWN_TIMEOUT = 10

_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_BYTES = 64 * 1024
_PARTIAL_OUTPUT_BYTES = 4096
# Symlinks are followed this many times before a path is reported as a loop, as Linux's `MAXSYMLINKS`.
_MAX_SYMLINKS = 40

_NO_WORKING_DIR = 'no-working-dir'
_NO_SETSID = 'the sandbox image has no `setsid`, which stopping a command on timeout or cancellation needs'

# A process's start time, which with its PID names it uniquely: a stop must not kill a process that reused the PID.
# `/proc/<pid>/stat` is read whole because a command name may hold spaces; the start time is the 20th field after
# the name. `ps` keeps the host-backed test fake working on macOS.
_IDENTIFY = (
    '_pydantic_ai_start() { '
    'if [ -r "/proc/$1/stat" ]; then '
    '_s=$(cat "/proc/$1/stat" 2>/dev/null) || return 0; _s=${_s##*) }; set -- $_s; echo "${20}"; '
    'else LC_ALL=C ps -o lstart= -p "$1" 2>/dev/null | tr -d \' \'; fi; }; '
)

# Run as `sh -c _JOB sh <directory> <argv>` in a session of its own: records its PID and start time, runs the
# command with stdin at EOF and its output in files, and records the exit status last, under a temporary name,
# so the status file is complete once it exists.
_JOB = (
    _IDENTIFY + 'D=$1; shift; echo "$$ $(_pydantic_ai_start $$)" > "$D/pid"; '
    '"$@" </dev/null >"$D/out" 2>"$D/err"; echo $? > "$D/rc.tmp"; mv "$D/rc.tmp" "$D/rc"'
)


class _Missing(Exception):
    """A path the file API does not find, before telling a missing path from a deleted sandbox."""


def _auth_error(error: ClientAuthenticationError) -> WorkspaceUnavailableError:
    return WorkspaceUnavailableError(
        f'{safe_credential_reason(error)}. Azure rejected the credentials, or they lack the {_ROLE!r} role on the '
        'sandbox group.'
    )


def _gone_message(sandbox_id: str) -> str:
    return (
        f'The Azure Container Apps sandbox {sandbox_id!r} no longer exists, or cannot be resumed. '
        "Pass `workspace='new'` to start a fresh sandbox."
    )


# The kernel's own messages, as a file API reporting `errno` passes them on; most specific first.
_PATH_ERRORS: tuple[tuple[str, type[OSError]], ...] = (
    ('file exists', FileExistsError),
    ('already exists', FileExistsError),
    ('permission denied', PermissionError),
    ('not a directory', NotADirectoryError),
    ('is a directory', IsADirectoryError),
    ('too many levels of symbolic links', OSError),
)


def _path_error(message: str, path: str) -> OSError | None:
    lowered = message.lower()
    for marker, builtin in _PATH_ERRORS:
        if marker in lowered:
            return builtin(f'{message.strip()} (in the Azure Container Apps sandbox: {path!r})')
    return None


def _not_found(path: str) -> FileNotFoundError:
    return FileNotFoundError(f'No such file or directory in the Azure Container Apps sandbox: {path!r}')


def _require_env(name: str) -> str:
    value = os.environ.get(name, '')
    if not value:
        raise WorkspaceUnavailableError(
            f'No Azure Container Apps sandbox group configured: set {name} in the environment, or pass a '
            '`SandboxGroupClient` as `client=`.'
        )
    return value


class _OwnedClient:
    """A `SandboxGroupClient` opened from the environment, with the credential it closes along with it."""

    def __init__(self, client: SandboxGroupClient, credential: DefaultAzureCredential) -> None:
        self.client = client
        self.credential = credential

    @classmethod
    async def open(cls) -> _OwnedClient:
        """Build the client and credential from the environment; a failure closes the credential already built."""
        endpoint = os.environ.get(ENV_ENDPOINT) or endpoint_for_region(_require_env(ENV_REGION))
        subscription_id = _require_env(ENV_SUBSCRIPTION_ID)
        resource_group = _require_env(ENV_RESOURCE_GROUP)
        sandbox_group = _require_env(ENV_SANDBOX_GROUP)
        credential = DefaultAzureCredential()
        try:
            client = SandboxGroupClient(
                endpoint,
                credential,
                subscription_id=subscription_id,
                resource_group=resource_group,
                sandbox_group=sandbox_group,
            )
        except BaseException:
            with anyio.move_on_after(_TEARDOWN_TIMEOUT, shield=True):
                await credential.close()
            raise
        return cls(client, credential)

    async def close(self) -> None:
        """Close the client and its credential; bounded and shielded, a failure is logged."""
        with anyio.move_on_after(_TEARDOWN_TIMEOUT, shield=True) as deadline:
            for name, close in (('client', self.client.close), ('credential', self.credential.close)):
                try:
                    await close()
                except Exception as error:
                    logger.warning('Could not close the Azure Container Apps sandbox %s: %r', name, error)
        if deadline.cancelled_caught:
            logger.warning(
                'Closing the Azure Container Apps sandbox client did not complete within %ss.', _TEARDOWN_TIMEOUT
            )


async def destroy_sandbox(client: SandboxGroupClient | None, sandbox_id: str) -> None:
    """Delete a sandbox without resuming it; one that is already gone returns quietly.

    Without `client`, the sandbox group comes from the environment, as for a backend without one.
    """
    require_asyncio(_ASYNCIO_ONLY)
    owned = await _OwnedClient.open() if client is None else None
    group = owned.client if owned is not None else client
    assert group is not None
    try:
        await group.delete_sandbox(sandbox_id)
    except ResourceNotFoundError:
        return
    except ClientAuthenticationError as error:
        raise _auth_error(error) from error
    finally:
        if owned is not None:
            await owned.close()


class AzureContainerAppsSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem):
    """An [Azure Container Apps sandbox](https://learn.microsoft.com/azure/container-apps/sandboxes-overview) as a Pydantic AI [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend].

    Commands and file operations run inside a microVM in an Azure Container Apps sandbox group, not on the host.

    Building one does no I/O. The first operation creates a sandbox, or attaches to the one `ref` names and resumes
    it if it is suspended; `get_sandbox()` returns its `SandboxClient`. The backend does not delete the sandbox:
    `AzureContainerAppsSandbox.destroy(ref)` does. A sandbox suspends when it is not used for `auto_suspend_seconds`,
    and the backend resumes it before the next operation after that long.

    The service cannot cancel a command or bound its run time, so each command runs detached, in a session of its own
    with stdin at EOF and its output in files under `/tmp`, and the backend polls until it exits. A timeout or
    cancellation stops its process group with another command. The image needs a POSIX `sh` with the usual tools
    (`env`, `base64`, `head`, `tail`, `wc`, `dirname`, `mkdir`, `rm` and others), plus `setsid` and GNU `readlink`,
    which `ubuntu` has.

    The Azure SDK runs every request on asyncio, so under Trio every operation raises `UserError`.

    Args:
        client: The `SandboxGroupClient` (from `azure.containerapps.sandbox.aio`) of the sandbox group to create or
            attach in; the caller closes it. Without one, the backend opens its own on first use, for the group
            `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP` and `AZURE_CONTAINERAPPS_SANDBOX_GROUP` name in the region
            `AZURE_CONTAINERAPPS_SANDBOX_REGION` (or at `AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT`), authenticated with
            `azure.identity.aio.DefaultAzureCredential`, and closes it in `aclose()`.
        ref: Identity of an existing sandbox in that group to attach to on first use.
        disk: Public image a newly created sandbox starts from, `'ubuntu'` when no source is given.
        disk_id: Private image a newly created sandbox starts from, instead of `disk`.
        snapshot_id: Snapshot a newly created sandbox starts from, instead of `disk`.
        cpu: CPU of a newly created sandbox, in Kubernetes quantity form such as `'1000m'`.
        memory: Memory of a newly created sandbox, in Kubernetes quantity form such as `'2048Mi'`.
        auto_suspend_seconds: Seconds without use after which Azure suspends a newly created sandbox. The backend
            resumes a sandbox, also an attached one, before the first operation after it has been unused this long.
        auto_suspend_mode: What a suspended sandbox keeps: `'Memory'` (disk and memory, so processes resume) or
            `'Disk'` (disk only).
        working_dir: Absolute directory commands start in and relative paths resolve against. Created in a sandbox
            this backend creates; an attached sandbox must already have it. `None` uses the sandbox's own.
        env: Environment variables every command gets, also on an attached sandbox; a command's `env` is layered on
            top. Nothing is read from the host.
    """

    def __init__(
        self,
        *,
        client: SandboxGroupClient | None = None,
        ref: WorkspaceRef | None = None,
        disk: str | None = None,
        disk_id: str | None = None,
        snapshot_id: str | None = None,
        cpu: str = DEFAULT_CPU,
        memory: str = DEFAULT_MEMORY,
        auto_suspend_seconds: int = DEFAULT_AUTO_SUSPEND_SECONDS,
        auto_suspend_mode: AutoSuspendMode = 'Memory',
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if ref is not None:
            check_provider(ref, PROVIDER)
            if not ref.id.strip():
                raise ValueError('Azure Container Apps workspace ref id cannot be empty')
        if sum(source is not None for source in (disk, disk_id, snapshot_id)) > 1:
            raise ValueError('pass at most one of `disk`, `disk_id` and `snapshot_id`')
        if type(auto_suspend_seconds) is not int or auto_suspend_seconds < 1:
            raise ValueError(f'auto_suspend_seconds must be an integer of at least 1, got {auto_suspend_seconds!r}.')
        check_env(env)
        self._client = client
        # The client this backend opened from the environment, when `client` is `None`.
        self._owned: _OwnedClient | None = None
        self._ref = ref
        self._disk = disk if disk_id is None and snapshot_id is None else None
        if self._disk is None and disk_id is None and snapshot_id is None:
            self._disk = DEFAULT_DISK
        self._disk_id = disk_id
        self._snapshot_id = snapshot_id
        self._cpu = cpu
        self._memory = memory
        self._auto_suspend_seconds = auto_suspend_seconds
        self._auto_suspend_mode: AutoSuspendMode = auto_suspend_mode
        self._working_dir = absolute_path('working_dir', working_dir)
        self._env = dict(env or {})
        self._sandbox: SandboxClient | None = None
        # When the sandbox was last used, on the monotonic clock; `None` until it is known to run.
        self._last_used: float | None = None
        # `working_dir()` must return a canonical absolute path, resolved once with `pwd -P`.
        self._resolved_working_dir: str | None = None
        # A sandbox this backend created still needs its `working_dir` made.
        self._working_dir_pending = False
        self._lock = anyio.Lock()
        # Set while nothing will call `aclose()`: the owned client then closes when the last operation ends.
        self._close_after_operation = False
        # Set by `get_sandbox()`: the client it returned is in use, so the owned client stays open until `aclose()`.
        self._held = False
        self._operations = 0

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._ref

    async def get_sandbox(self) -> SandboxClient:
        """Return the sandbox's `SandboxClient`, for features the workspace API does not cover, such as snapshots.

        On a backend with no sandbox yet this creates one, or attaches to the one `ref` names and resumes it.
        Attaching to a sandbox that no longer exists raises `WorkspaceUnavailableError`; nothing is created in its
        place. The client shares this backend's connection. When the backend opened that connection itself (no
        `client=`), it stays open until `aclose()`, which `AzureContainerAppsSandbox` calls when the run ends: a client
        fetched during a run works until the run ends, and one fetched afterwards until you call `aclose()`.
        """
        async with self._operation():
            sandbox = await self._acquire()
            self._held = True
            return sandbox

    async def aclose(self) -> None:
        """Close the `SandboxGroupClient` this backend opened for itself.

        A client passed as `client=` is left alone, and the sandbox keeps running until it suspends. A later operation
        opens a new client and attaches by `ref`. `AzureContainerAppsSandbox` calls this when the run that used the
        backend ends.
        """
        if self._owned is None or not running_on_asyncio():
            return
        self._held = False
        if self._operations:
            # An operation in flight, such as a cancelled command still being stopped, needs the client: the last
            # one to finish closes it.
            self._close_after_operation = True
            return

        async def close() -> None:
            # Under the lock, so a sandbox still being created is recorded before its client closes.
            async with self._lock:
                owned = self._detach_client()
            if owned is not None:
                await owned.close()

        await run_to_completion(close)

    def _detach_client(self) -> _OwnedClient | None:
        """Forget the owned client and the sandbox client built on it; a later operation attaches by `ref` again."""
        owned, self._owned = self._owned, None
        self._sandbox = None
        self._held = False
        self._last_used = None
        return owned

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None]:
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            if self._operations == 0 and self._close_after_operation and not self._held and self._owned is not None:
                # Detached before any await, so an operation starting meanwhile opens its own client.
                owned = self._detach_client()
                assert owned is not None
                await run_to_completion(owned.close)

    async def _acquire(self) -> SandboxClient:
        """The client of a running sandbox, creating, attaching, or resuming it as needed."""
        require_asyncio(_ASYNCIO_ONLY)
        async with self._lock:
            group = self._client
            if group is None:
                if self._owned is None:
                    self._owned = await _OwnedClient.open()
                group = self._owned.client
            if (ref := self._ref) is None:
                # Creation finishes even if the caller is cancelled, so the sandbox is recorded once Azure answers.
                # No deadline of our own: one could expire after Azure created the sandbox, before its id came back.
                ref = await run_to_completion(lambda: self._create(group))
            sandbox = self._sandbox
            if sandbox is None:
                sandbox = self._sandbox = group.get_sandbox_client(ref.id)
            now = time.monotonic()
            if self._last_used is None or now - self._last_used >= self._auto_suspend_seconds:
                await self._ensure_running(sandbox, ref.id)
            self._last_used = time.monotonic()
            if self._working_dir_pending:
                # A caller cancelled during creation stops here; the next operation makes the directory.
                await anyio.lowlevel.checkpoint_if_cancelled()
                await self._make_working_dir(sandbox)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return sandbox

    async def _create(self, group: SandboxGroupClient) -> WorkspaceRef:
        """Create a sandbox; a request Azure refuses, such as an unknown image, is `WorkspaceUnavailableError`."""
        try:
            sandbox = await group.create_sandbox(
                disk=self._disk,
                disk_id=self._disk_id,
                snapshot_id=self._snapshot_id,
                cpu=self._cpu,
                memory=self._memory,
                auto_suspend_seconds=self._auto_suspend_seconds,
                auto_suspend_mode=self._auto_suspend_mode,
            )
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        except HttpResponseError as error:
            # A 4xx is a refusal no retry can fix; throttling and server errors stay transient.
            status = error.status_code
            if status is None or status == 429 or not 400 <= status < 500:
                raise
            raise WorkspaceUnavailableError(
                f'Could not create an Azure Container Apps sandbox: {error.message}'
            ) from error
        self._ref = ref = WorkspaceRef(provider=PROVIDER, id=sandbox.sandbox_id)
        self._sandbox = sandbox
        self._working_dir_pending = self._working_dir is not None
        # Logged at creation, so the id can be found whatever ends the run before it is stored.
        logger.info('Created Azure Container Apps sandbox %s', sandbox.sandbox_id)
        return ref

    async def _ensure_running(self, sandbox: SandboxClient, sandbox_id: str) -> None:
        try:
            await sandbox.ensure_running(timeout=_LIFECYCLE_TIMEOUT)
        except ResourceNotFoundError as error:
            raise WorkspaceUnavailableError(_gone_message(sandbox_id)) from error
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        except RuntimeError as error:
            # Deleting, failed, or administratively disabled: `ensure_running` cannot resume it.
            raise WorkspaceUnavailableError(f'{_gone_message(sandbox_id)} Azure reported: {error}') from error

    async def _make_working_dir(self, sandbox: SandboxClient) -> None:
        directory = self._working_dir
        assert directory is not None
        with anyio.CancelScope(shield=True):
            result = await self._exec(sandbox, shlex.join(['mkdir', '-p', '--', directory]))
            if result.exit_code != 0:
                raise WorkspaceError(
                    f'Could not create working_dir {directory!r} in Azure Container Apps sandbox '
                    f'{sandbox.sandbox_id}: {result.stderr.strip()}'
                )
            self._working_dir_pending = False

    async def _exec(self, sandbox: SandboxClient, line: str) -> ExecResult:
        """Run one of the backend's own short commands, its HTTP errors mapped to the protocol's."""
        async with self._mapped_errors(sandbox, None):
            return await sandbox.exec(line, read_timeout=_REQUEST_TIMEOUT)

    async def _call(self, sandbox: SandboxClient, path: str, call: Callable[[], Awaitable[_T]]) -> _T:
        """Make one file API call on `path`, its HTTP errors mapped to the protocol's."""
        try:
            async with self._mapped_errors(sandbox, path):
                return await call()
        except _Missing:
            raise _not_found(path) from None

    @asynccontextmanager
    async def _mapped_errors(self, sandbox: SandboxClient, path: str | None) -> AsyncGenerator[None]:
        """Map the SDK's HTTP errors onto the protocol's typed failures.

        Rejected credentials and a gone sandbox end the run. A 404 on a file call is a missing path, unless the
        sandbox itself is gone. Another 4xx on a file call is the builtin `OSError` its message names, or a
        `WorkspaceError`. Throttling, server errors and transport failures propagate unchanged, as transient.
        """
        try:
            yield
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        except ResourceNotFoundError as error:
            if path is None or not await self._sandbox_exists(sandbox):
                raise WorkspaceUnavailableError(_gone_message(sandbox.sandbox_id)) from error
            raise _Missing from error
        except HttpResponseError as error:
            status = error.status_code
            if status is None or status == 429 or not 400 <= status < 500:
                raise
            message = error.message or str(error)
            if path is not None and (builtin := _path_error(message, path)) is not None:
                raise builtin from error
            raise WorkspaceError(f'The Azure Container Apps sandbox refused the request: {message}') from error

    async def _sandbox_exists(self, sandbox: SandboxClient) -> bool:
        """Whether the sandbox is still there; a probe that fails for another reason counts as there."""
        try:
            await sandbox.get()
        except ResourceNotFoundError:
            return False
        except Exception:
            logger.debug('Could not look up Azure Container Apps sandbox %s', sandbox.sandbox_id, exc_info=True)
        return True

    async def working_dir(self) -> str:
        """The canonical absolute directory commands start in, resolved once with `pwd -P`."""
        async with self._operation():
            if self._resolved_working_dir is None:
                sandbox = await self._acquire()
                result = await self._exec(sandbox, self._in_working_dir('pwd -P'))
                printed = result.stdout.removesuffix('\n')
                if result.exit_code != 0 or not posixpath.isabs(printed):
                    raise WorkspaceError(
                        f'Could not determine the working directory of Azure Container Apps sandbox '
                        f'{sandbox.sandbox_id}: `pwd -P` exited {result.exit_code} and printed {result.stdout!r}.'
                    )
                self._resolved_working_dir = printed
            return self._resolved_working_dir

    def _in_working_dir(self, line: str) -> str:
        if self._working_dir is None:
            return line
        return f'cd -- {shlex.quote(self._working_dir)} && {line}'

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run a command detached, poll until it exits, and return its output; stop it on timeout or cancellation."""
        async with self._operation():
            check_timeout(timeout)
            argv = command_argv(command, shell)
            check_env(env)
            # Acquiring the sandbox has its own bound; the timeout is the command's alone.
            sandbox = await self._acquire()
            assignments = [f'{name}={value}' for name, value in {**self._env, **(env or {})}.items()]
            # `env` sets the environment, then `EXEC_SCRIPT` runs the program with stdin at EOF, exiting 127 when it
            # is missing. A fixed `/bin/sh` keeps `env` from reading an `argv[0]` containing `=` as an assignment.
            job = ['env', '--', *assignments, '/bin/sh', '-c', EXEC_SCRIPT, 'sh', *argv]
            directory = f'/tmp/pydantic-ai-{uuid.uuid4().hex}'
            quoted = shlex.quote(directory)
            # A missing working directory is recorded as the status, for `_result` to report.
            cd = (
                ''
                if self._working_dir is None
                else f'cd -- {shlex.quote(self._working_dir)} || {{ echo {_NO_WORKING_DIR} > {quoted}/rc; exit 0; }}; '
            )
            # `setsid` makes the job a process group the stop can kill; without it, the stop would kill only the job's
            # wrapper and leave the command running, so a custom image without it is refused before anything starts.
            launch = (
                f'command -v setsid >/dev/null 2>&1 || {{ echo {shlex.quote(_NO_SETSID)} >&2; exit 1; }}; '
                f'mkdir -m 700 -- {quoted} || exit 1; {cd}'
                f'setsid /bin/sh -c {shlex.quote(_JOB)} sh {quoted} {shlex.join(job)} </dev/null >/dev/null 2>&1 &'
            )
            partial = ('', '')

            async def stop() -> None:
                nonlocal partial
                result = await sandbox.exec(_stop_script(directory), read_timeout=_STOP_GRACE)
                partial = _decode_tails(result.stdout)

            status: str | None = None
            async with command_deadline(timeout, stop=stop, output=lambda: partial, grace=_STOP_GRACE):

                async def start() -> None:
                    result = await self._exec(sandbox, launch)
                    if result.exit_code != 0:
                        raise WorkspaceError(
                            f'Could not start the command in Azure Container Apps sandbox {sandbox.sandbox_id}: '
                            f'{result.stderr.strip()}'
                        )

                # Run to its end even if the caller is cancelled meanwhile, so the stop finds the command it started.
                await run_to_completion(start)
                while status is None:
                    status = await self._wait(sandbox, directory)
                    self._last_used = time.monotonic()
            try:
                return await self._result(sandbox, directory, status)
            finally:
                await stop_shielded(
                    lambda: self._exec(sandbox, shlex.join(['rm', '-rf', '--', directory])), grace=_TEARDOWN_TIMEOUT
                )

    async def _wait(self, sandbox: SandboxClient, directory: str) -> str | None:
        """Wait up to `_WAIT_SECONDS` in the sandbox for the command to exit; its status line, or `None` if it runs."""
        quoted = shlex.quote(directory)
        polls = _WAIT_SECONDS * 10
        script = (
            f'D={quoted}; i=0; while [ ! -e "$D/rc" ] && [ -d "$D" ] && [ "$i" -lt {polls} ]; do '
            'sleep 0.1; i=$((i+1)); done; '
            '[ -d "$D" ] || { echo gone; exit 0; }; [ -e "$D/rc" ] || { echo running; exit 0; }; '
            'echo "done $(head -c 32 "$D/rc") $(wc -c < "$D/out" 2>/dev/null || echo 0) '
            '$(wc -c < "$D/err" 2>/dev/null || echo 0)"'
        )
        result = await self._exec(sandbox, script)
        line = result.stdout.strip()
        if line == 'running':
            return None
        if line == 'gone':
            raise WorkspaceError(
                f'The command in Azure Container Apps sandbox {sandbox.sandbox_id} removed {directory}, where its '
                'output was being kept, so its result is lost.'
            )
        if not line.startswith('done '):
            raise WorkspaceError(f'Unexpected answer while waiting for the command: {result.stdout[:200]!r}')
        return line

    async def _result(self, sandbox: SandboxClient, directory: str, status: str) -> CommandResult:
        _, *fields = status.split()
        if fields[:1] == [_NO_WORKING_DIR]:
            raise WorkspaceError(
                f'working_dir {self._working_dir!r} does not exist in Azure Container Apps sandbox '
                f'{sandbox.sandbox_id}. Create it there, or pass a working_dir that exists.'
            )
        try:
            exit_code, out_size, err_size = (int(field) for field in fields)
        except ValueError:
            # A process the command left in the background replaced the status file.
            raise WorkspaceError(f'The command recorded an exit status that is not a number: {status!r}') from None
        if out_size + err_size > _MAX_OUTPUT_BYTES:
            previews = await self._exec(
                sandbox,
                f'D={shlex.quote(directory)}; head -c {_OUTPUT_PREVIEW_BYTES} "$D/out" | base64 | tr -d "\\n"; echo; '
                f'head -c {_OUTPUT_PREVIEW_BYTES} "$D/err" | base64 | tr -d "\\n"; echo',
            )
            stdout, stderr = _decode_tails(previews.stdout)
            raise WorkspaceOutputLimitError(
                'Azure Container Apps command output exceeded the 10 MiB limit; redirect it to a file and read part '
                'of it instead',
                limit=_MAX_OUTPUT_BYTES,
                stdout=stdout,
                stderr=stderr,
            )
        stdout = await self._call(sandbox, f'{directory}/out', lambda: sandbox.read_file(f'{directory}/out'))
        stderr = await self._call(sandbox, f'{directory}/err', lambda: sandbox.read_file(f'{directory}/err'))
        # A process the command left in the background may still be writing, so the reads stop at what was counted.
        return CommandResult(
            exit_code=exit_code,
            stdout=stdout[:out_size].decode(errors='replace'),
            stderr=stderr[:err_size].decode(errors='replace'),
        )

    async def _resolve(self, sandbox: SandboxClient, path: str) -> FileInfo:
        """`stat_file` of `path`, following symlinks; a loop is `OSError`."""
        current = path
        for _ in range(_MAX_SYMLINKS):
            info = await self._call(sandbox, path, lambda: sandbox.stat_file(current))
            target = info.symbolic_link_target
            if not info.is_symbolic_link or target is None:
                return info
            current = target if posixpath.isabs(target) else posixpath.join(posixpath.dirname(current), target)
        raise OSError(f'Too many levels of symbolic links in the Azure Container Apps sandbox: {path!r}')

    async def read_bytes(self, path: str) -> bytes:
        async with self._operation():
            sandbox = await self._acquire()
            info = await self._resolve(sandbox, path)
            if info.is_directory:
                raise IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {path!r}')
            # The file API reports no file type, and a FIFO or a device reads as an empty file: reading a FIFO would
            # wait for a writer, and `/dev/zero` would never end. Only the shell can tell them from an empty file.
            if info.size == 0 and (await self._exec(sandbox, f'[ -f {shlex.quote(path)} ]')).exit_code != 0:
                raise OSError(f'Not a regular file in the Azure Container Apps sandbox: {path!r}')
            return await self._call(sandbox, path, lambda: sandbox.read_file(path))

    async def write_bytes(self, path: str, data: bytes) -> None:
        async with self._operation():
            sandbox = await self._acquire()
            try:
                await self._write(sandbox, path, data)
                return
            except (OSError, WorkspaceError, ServiceRequestError):
                # The file API's wording is not a contract: a directory in the way, a file where a parent directory
                # should be, or a FIFO or a device (whose write ends with the service dropping the connection) is told
                # by the shell, as the local backend reports it. Other failures, a real network error among them, keep
                # their mapping.
                cause = await self._write_failure(sandbox, path, shown=path)
                if not isinstance(cause, str):
                    if cause is not None:
                        raise cause from None
                    raise
            # A symlink as the last component, which the file API refuses to write through: write where it leads, as
            # a local write does, once (`readlink -m` resolves every link it can, and a loop is left to fail). Its
            # errors name the path the caller gave.
            try:
                await self._write(sandbox, cause, data, shown=path)
            except (OSError, WorkspaceError, ServiceRequestError):
                failure = await self._write_failure(sandbox, cause, shown=path)
                if isinstance(failure, OSError):
                    raise failure from None
                raise

    async def _write(self, sandbox: SandboxClient, path: str, data: bytes, *, shown: str | None = None) -> None:
        # Streamed: aiohttp warns that sending a large `bytes` body at once can hold up the event loop. The SDK's
        # annotation says `str | bytes`, but it passes any other body to the generated operation, which takes a stream.
        body = io.BytesIO(data)
        await self._call(sandbox, shown or path, lambda: sandbox.write_file(path, body, create_dirs=True))  # pyright: ignore[reportArgumentType]

    async def _write_failure(self, sandbox: SandboxClient, path: str, *, shown: str) -> OSError | str | None:
        """Why writing `path` failed, as the local backend reports it for `shown`, or the path a symlink resolves to."""
        quoted = shlex.quote(path)
        result = await self._exec(
            sandbox,
            f'p={quoted}; [ -d "$p" ] && exit 21; d=$(dirname -- "$p"); '
            'while [ "$d" != / ] && [ "$d" != . ]; do [ -e "$d" ] && { [ -d "$d" ] || exit 20; break; }; '
            'd=$(dirname -- "$d"); done; [ -e "$p" ] && [ ! -f "$p" ] && exit 23; '
            # `-m` resolves a dangling link too, to the file a write would create; a loop fails and keeps the error.
            '[ -L "$p" ] && t=$(readlink -m -- "$p") && { printf %s "$t"; exit 22; }; exit 0',
        )
        if result.exit_code == 21:
            return IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {shown!r}')
        if result.exit_code == 20:
            return NotADirectoryError(f'Not a directory in the Azure Container Apps sandbox: {shown!r}')
        if result.exit_code == 23:
            return OSError(f'Not a regular file in the Azure Container Apps sandbox: {shown!r}')
        if result.exit_code == 22 and result.stdout:
            return result.stdout
        return None

    async def stat(self, path: str) -> FileEntry:
        async with self._operation():
            sandbox = await self._acquire()
            info = await self._resolve(sandbox, path)
            return FileEntry(
                name=posixpath.basename(path.rstrip('/')) or path,
                path=path,
                is_dir=info.is_directory,
                size=None if info.is_directory else info.size,
            )

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        async with self._operation():
            sandbox = await self._acquire()
            info = await self._resolve(sandbox, path)
            if not info.is_directory:
                raise NotADirectoryError(f'Not a directory in the Azure Container Apps sandbox: {path!r}')
            listing = await self._call(sandbox, path, lambda: sandbox.list_files(path))
            entries = [entry for entry in listing.entries if entry.name not in ('.', '..')]
            resolved: list[FileEntry | None] = [None] * len(entries)
            limit = anyio.Semaphore(16)

            async def resolve(index: int, entry: FileInfo) -> None:
                entry_path = posixpath.join(path, entry.name)
                target: FileInfo | None = entry
                if entry.is_symbolic_link:
                    # Symlinks need a round trip each; a dangling or looping one lists as a file with no size.
                    async with limit:
                        try:
                            target = await self._resolve(sandbox, entry_path)
                        except OSError:
                            target = None
                is_dir = target is not None and target.is_directory
                size = None if target is None or is_dir else target.size
                resolved[index] = FileEntry(name=entry.name, path=entry_path, is_dir=is_dir, size=size)

            async with anyio.create_task_group() as group:
                for index, entry in enumerate(entries):
                    group.start_soon(resolve, index, entry)
            return [entry for entry in resolved if entry is not None]

    async def make_dir(self, path: str) -> None:
        async with self._operation():
            sandbox = await self._acquire()
            result = await self._exec(sandbox, self._in_working_dir(shlex.join(['mkdir', '-p', '--', path])))
            if result.exit_code != 0:
                raise _path_error(result.stderr, path) or WorkspaceError(
                    f'Could not create directory {path!r}: {result.stderr.strip()}'
                )

    async def remove(self, path: str) -> None:
        async with self._operation():
            # The removal is recursive, so refuse the working directory and its ancestors, like the built-in
            # backends. The leaf stays unresolved: removing a link removes only the link.
            root = await self.working_dir()
            parent = await Workspace(self).realpath(posixpath.dirname(path) or '.')
            target = posixpath.normpath(posixpath.join(parent, posixpath.basename(path)))
            if root == target or root.startswith(target.rstrip('/') + '/'):
                raise ValueError('cannot remove the workspace root or its ancestor')
            sandbox = await self._acquire()
            quoted = shlex.quote(path)
            result = await self._exec(
                sandbox,
                self._in_working_dir(f'{{ [ -e {quoted} ] || [ -L {quoted} ]; }} || exit 2; rm -rf -- {quoted}'),
            )
            if result.exit_code == 2:
                raise _not_found(path)
            if result.exit_code != 0:
                raise _path_error(result.stderr, path) or WorkspaceError(
                    f'Could not remove {path!r}: {result.stderr.strip()}'
                )

    async def exists(self, path: str) -> bool:
        async with self._operation():
            sandbox = await self._acquire()
            result = await self._exec(sandbox, self._in_working_dir(shlex.join(['test', '-e', path])))
            return result.exit_code == 0


def _stop_script(directory: str) -> str:
    """Stop the command's process group unless it has exited, print the tail of its output, and remove its files.

    The launch has finished when this runs, so a missing directory means the command never started. One that has
    just started gets up to 5 seconds to record its PID. The PID is killed only while its start time matches the
    recorded one, so a PID reused by another process is left alone.
    """
    quoted = shlex.quote(directory)
    return (
        f'{_IDENTIFY}D={quoted}; [ -d "$D" ] || exit 0; i=0; '
        'while [ ! -s "$D/pid" ] && [ ! -e "$D/rc" ] && [ "$i" -lt 50 ]; do sleep 0.1; i=$((i+1)); done; '
        'if [ ! -e "$D/rc" ] && [ -s "$D/pid" ]; then read p t < "$D/pid"; '
        'if [ "$(_pydantic_ai_start "$p")" = "$t" ]; then '
        'kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; sleep 0.1; '
        'kill -KILL -"$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null; fi; fi; '
        f'tail -c {_PARTIAL_OUTPUT_BYTES} "$D/out" 2>/dev/null | base64 | tr -d "\\n"; echo; '
        f'tail -c {_PARTIAL_OUTPUT_BYTES} "$D/err" 2>/dev/null | base64 | tr -d "\\n"; echo; '
        'rm -rf -- "$D"; true'
    )


def _decode_tails(printed: str) -> tuple[str, str]:
    """The stdout and stderr a script printed as two lines of base64; what cannot be decoded reads as empty."""
    lines = [*printed.splitlines(), '', ''][:2]
    decoded: list[str] = []
    for line in lines:
        try:
            decoded.append(base64.b64decode(line.strip(), validate=True).decode(errors='replace'))
        except ValueError:
            decoded.append('')
    return decoded[0], decoded[1]
