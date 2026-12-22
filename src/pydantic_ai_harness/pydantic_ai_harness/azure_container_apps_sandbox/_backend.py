"""An Azure Container Apps sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK behavior verified against `azure-containerapps-sandbox` 1.0.0b2
(https://pypi.org/project/azure-containerapps-sandbox/), API version `2026-09-01-preview`, and checked on 2026-12-17
and 2026-12-18 against a live sandbox group in swedencentral, where `WorkspaceBackendSuite` passes except for two
rules that skip there (root bypasses file permissions, and the backend has no `SupportsRealpath`):

- `SandboxGroupClient.create_sandbox` returns on the service's HTTP 201, before the sandbox is `Running` (its state
  may still be `Creating`). A sandbox starts from exactly one of a public image (`disk`, `'ubuntu'` by default), a
  private one (`disk_id`), or a snapshot (`snapshot_id`). When restoring from `snapshot_id`, the SDK sends only the
  snapshot reference and omits `cpu`, `memory`, `lifecycle`, and `labels`.
- `SandboxClient.ensure_running` resumes a suspended/stopped/idle sandbox and polls until it runs, within its own
  `timeout`; it raises `RuntimeError` for terminal, disabled, or transitional (`Creating`, `Stopping`) states, so
  transitional states are waited out via `get()` before calling `ensure_running`.
- `SandboxClient.exec(command, working_directory=)` runs a shell command line and answers with its exit code, stdout
  and stderr as text once it exits. It takes no timeout, environment, or stdin, and nothing can cancel it, so commands
  here run detached and are stopped with a second `exec` (see `AzureContainerAppsSandboxBackend.run`).
- The file API (`read_file`, `write_file`, `stat_file`, `list_files`, `delete_file`, `mkdir`) moves bytes.
  `stat_file` and `list_files` describe a symlink itself (`is_symbolic_link`, `symbolic_link_target`), not what it
  points to, and their `mode` holds the permission bits only: a FIFO or a device reads as a regular file, size 0.
  `read_file` on a FIFO waits for a writer. `write_file` on one ends with the service dropping the connection, which
  the SDK raises as `ServiceRequestError`.
- `write_file` refuses a path whose last component is a symlink, dangling or not, with HTTP 400 "too many levels of
  symbolic links", so a write through a link resolves the target via `stat_file` and writes there once.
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
from enum import Enum
from typing import TYPE_CHECKING, Literal, TypeVar

import anyio
import anyio.lowlevel

from pydantic_ai.durable_exec._workspace import workspace_create_token
from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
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
    lifecycle_span,
    new_create_name,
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
        ServiceResponseError,
    )
    from azure.identity.aio import DefaultAzureCredential
except ImportError as _import_error:
    raise ImportError(
        'Install `pydantic-ai-harness[azure-container-apps]` (Python 3.13 or later) to use AzureContainerAppsSandbox.'
    ) from _import_error

logger = logging.getLogger(__name__)

_T = TypeVar('_T')

PROVIDER = 'azure-container-apps'

AutoSuspendMode = Literal['Memory', 'Disk']
"""What a suspended sandbox keeps: its disk and memory, or its disk alone."""

_AUTO_SUSPEND_MODES = ('Memory', 'Disk')

DEFAULT_DISK = 'ubuntu'
DEFAULT_CPU = '1000m'
DEFAULT_MEMORY = '2048Mi'
DEFAULT_AUTO_SUSPEND_SECONDS = 300
DEFAULT_AUTO_SUSPEND_MODE: AutoSuspendMode = 'Memory'

# The environment a capability or backend without `client=` reads its sandbox group from.
ENV_SUBSCRIPTION_ID = 'AZURE_SUBSCRIPTION_ID'
ENV_RESOURCE_GROUP = 'AZURE_RESOURCE_GROUP'
ENV_SANDBOX_GROUP = 'AZURE_CONTAINERAPPS_SANDBOX_GROUP'
ENV_REGION = 'AZURE_CONTAINERAPPS_SANDBOX_REGION'
ENV_ENDPOINT = 'AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT'

_ROLE = 'Container Apps SandboxGroup Data Owner'
_ASYNCIO_ONLY = 'AzureContainerAppsSandbox needs the asyncio event loop: the Azure SDK runs every request on asyncio.'

# Bounds the create POST itself (no SDK retries) so a shielded create cannot block cancellation indefinitely.
_CREATE_TIMEOUT = 120
# Bounds waiting for a sandbox to reach Running (after create or on resume).
_LIFECYCLE_TIMEOUT = 300
_STATE_POLL_INTERVAL = 1.0
# Per-attempt read timeout for each short `exec` or file request the backend makes.
_REQUEST_TIMEOUT = 60
# How long one poll waits in the sandbox for a command to exit before answering that it still runs.
_WAIT_SECONDS = 10
_WAIT_TRANSIENT_RETRIES = 3
# Stopping a command is one `exec`, which waits up to 5 seconds for the command to have recorded its process.
_STOP_GRACE = 15
_TEARDOWN_TIMEOUT = 10

_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_BYTES = 64 * 1024
_PARTIAL_OUTPUT_BYTES = 4096
# Symlinks are followed this many times before a path is reported as a loop, as Linux's `MAXSYMLINKS`.
_MAX_SYMLINKS = 40

_TRANSITIONAL_STATES = frozenset({'creating', 'starting', 'stopping'})
_RESUMABLE_STATES = frozenset({'stopped', 'suspended', 'idle'})
_TERMINAL_STATES = frozenset({'deleting', 'failed'})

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

# Run as `sh -c _JOB sh <directory> <argv>` in a session of its own: honors a pre-start stop marker, publishes its
# PID and start time atomically, traps SIGTERM in the supervisor only (POSIX resets caught traps to SIG_DFL on exec
# so the command handles SIGTERM normally), stays alive briefly when `$D/stop` is set even if the immediate child
# dies before a descendant does so SIGKILL escalation always sees a verified leader PID, and publishes the exit
# status atomically last.
_JOB = (
    _IDENTIFY + 'D=$1; shift; [ ! -e "$D/stop" ] || exit 0; '
    'echo "$$ $(_pydantic_ai_start $$)" > "$D/pid.tmp" && mv "$D/pid.tmp" "$D/pid"; '
    '[ ! -e "$D/stop" ] || exit 0; '
    'trap ":" TERM; "$@" </dev/null >"$D/out" 2>"$D/err" & _c=$!; '
    'wait "$_c"; _rc=$?; while kill -0 "$_c" 2>/dev/null; do wait "$_c"; _rc=$?; done; '
    'if [ -e "$D/stop" ]; then sleep 5; exit 0; fi; '
    'echo "$_rc" > "$D/rc.tmp" && mv "$D/rc.tmp" "$D/rc"'
)


class _Missing(Exception):
    """A path the file API does not find, before telling a missing path from a deleted sandbox."""


class _NotRunning(Exception):
    """Azure refused an operation because the sandbox is suspended or stopped, before executing it."""


def _check_non_empty_strings(options: Mapping[str, str | None]) -> None:
    for name, value in options.items():
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f'{name} must be a non-empty string or None, got {value!r}.')


def _check_snapshot_compatibility(options: Mapping[str, object]) -> None:
    incompatible = [f'`{name}`' for name, value in options.items() if value is not None]
    if incompatible:
        names = ', '.join(incompatible)
        raise ValueError(
            f'Cannot combine `snapshot_id` with {names}: a sandbox restored from a snapshot keeps the '
            "snapshot's size and suspend policy."
        )


def check_create_options(
    *,
    disk: str | None,
    disk_id: str | None,
    snapshot_id: str | None,
    cpu: str | None,
    memory: str | None,
    auto_suspend_seconds: int | None,
    auto_suspend_mode: AutoSuspendMode | None,
) -> None:
    """Validate sandbox creation options; raises `ValueError` on invalid or conflicting values."""
    _check_non_empty_strings(
        {'disk': disk, 'disk_id': disk_id, 'snapshot_id': snapshot_id, 'cpu': cpu, 'memory': memory}
    )
    if sum(source is not None for source in (disk, disk_id, snapshot_id)) > 1:
        raise ValueError('Pass at most one of `disk`, `disk_id` and `snapshot_id`: a sandbox starts from one source.')
    if auto_suspend_seconds is not None and (type(auto_suspend_seconds) is not int or auto_suspend_seconds < 1):
        raise ValueError(f'auto_suspend_seconds must be an integer of at least 1, got {auto_suspend_seconds!r}.')
    if auto_suspend_mode is not None and auto_suspend_mode not in _AUTO_SUSPEND_MODES:
        raise ValueError(f"auto_suspend_mode must be 'Memory' or 'Disk', got {auto_suspend_mode!r}.")
    if snapshot_id is not None:
        _check_snapshot_compatibility(
            {
                'cpu': cpu,
                'memory': memory,
                'auto_suspend_seconds': auto_suspend_seconds,
                'auto_suspend_mode': auto_suspend_mode,
            }
        )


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
    # Inspect the diagnostic tail (after the last `: `) so a filename containing words like `file exists`
    # does not get misclassified as that error.
    tail = message.rsplit(': ', 1)[-1].lower()
    for marker, builtin in _PATH_ERRORS:
        if marker in tail:
            return builtin(f'{message.strip()} (in the Azure Container Apps sandbox: {path!r})')
    return None


def _error_detail_text(error: HttpResponseError) -> str:
    """Combine `error.message` and any ProblemDetails `detail`/`title` JSON field into one searchable string."""
    parts = [error.message or str(error)]
    json_fn = getattr(error.response, 'json', None)
    if callable(json_fn):
        try:
            body: object = json_fn()
        except ValueError:
            body = None
        if isinstance(body, Mapping):
            body_map: Mapping[object, object] = body  # pyright: ignore[reportUnknownVariableType]
            for key in ('detail', 'title', 'message'):
                value = body_map.get(key)
                if isinstance(value, str):
                    parts.append(value)
    return ' '.join(parts)


def _is_not_running_error(error: HttpResponseError) -> bool:
    if error.status_code != 409:
        return False
    lowered = _error_detail_text(error).lower()
    return any(marker in lowered for marker in ('not running', 'suspended', 'stopped', 'idle'))


def _is_transient_error(error: BaseException) -> bool:
    if isinstance(error, ServiceRequestError | ServiceResponseError | TimeoutError):
        return True
    if isinstance(error, HttpResponseError):
        status = error.status_code
        return status is None or status == 429 or status >= 500
    return False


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
        """Close the client and its credential, each with its own bounded shielded timeout."""
        for name, close in (('client', self.client.close), ('credential', self.credential.close)):
            with anyio.move_on_after(_TEARDOWN_TIMEOUT, shield=True) as deadline:
                try:
                    await close()
                except Exception as error:
                    logger.warning('Could not close the Azure Container Apps sandbox %s: %r', name, error)
            if deadline.cancelled_caught:
                logger.warning(
                    'Closing the Azure Container Apps sandbox %s did not complete within %ss.', name, _TEARDOWN_TIMEOUT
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
        # Disable the SDK's 10x 403 retry loop so a missing RBAC role fails immediately instead of waiting minutes.
        await group.delete_sandbox(sandbox_id, retry_total=0)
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
    and the backend resumes it before the next operation after that long (or if Azure reports it is not running).

    The service cannot cancel a command or bound its run time, so each command runs detached, in a session of its own
    with stdin at EOF and its output in files under `/tmp`, and the backend polls until it exits. A timeout or
    cancellation stops its process group with another command. The image needs a POSIX `sh` with the usual tools
    (`env`, `base64`, `head`, `tail`, `wc`, `dirname`, `mkdir`, `rm` and others) and `setsid`, which `ubuntu` has.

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
        snapshot_id: Snapshot a newly created sandbox starts from, instead of `disk`. Cannot be combined with `cpu`,
            `memory`, `auto_suspend_seconds`, or `auto_suspend_mode`.
        cpu: CPU of a newly created sandbox, in Kubernetes quantity form such as `'1000m'` (default).
        memory: Memory of a newly created sandbox, in Kubernetes quantity form such as `'2048Mi'` (default).
        auto_suspend_seconds: Seconds without use after which Azure suspends a newly created sandbox (`300` by
            default). The backend also resumes a sandbox after it has been unused this long.
        auto_suspend_mode: What a suspended sandbox keeps: `'Memory'` (default, disk and memory) or `'Disk'` (disk
            only).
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
        cpu: str | None = None,
        memory: str | None = None,
        auto_suspend_seconds: int | None = None,
        auto_suspend_mode: AutoSuspendMode | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if ref is not None:
            check_provider(ref, PROVIDER)
            if not ref.id.strip():
                raise ValueError('Azure Container Apps workspace ref id cannot be empty')
        check_create_options(
            disk=disk,
            disk_id=disk_id,
            snapshot_id=snapshot_id,
            cpu=cpu,
            memory=memory,
            auto_suspend_seconds=auto_suspend_seconds,
            auto_suspend_mode=auto_suspend_mode,
        )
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
        self._cpu = cpu if cpu is not None else DEFAULT_CPU
        self._memory = memory if memory is not None else DEFAULT_MEMORY
        self._auto_suspend_seconds = (
            auto_suspend_seconds if auto_suspend_seconds is not None else DEFAULT_AUTO_SUSPEND_SECONDS
        )
        self._auto_suspend_mode: AutoSuspendMode = (
            auto_suspend_mode if auto_suspend_mode is not None else DEFAULT_AUTO_SUSPEND_MODE
        )
        self._working_dir = absolute_path('working_dir', working_dir)
        self._env = dict(env or {})
        self._sandbox: SandboxClient | None = None
        # Stable label for reconciling a timed-out or dropped create response before issuing another POST.
        self._create_name: str | None = None
        self._create_ambiguous = False
        # True once cold startup (create or attach + running) has completed on the current client.
        self._ready = False
        # When the sandbox last succeeded an operation, on the monotonic clock; `None` forces a state check.
        self._last_used: float | None = None
        # `working_dir()` returns a canonical absolute path, resolved once per attachment with `pwd -P`.
        self._resolved_working_dir: str | None = None
        # A sandbox this backend created still needs its `working_dir` made.
        self._working_dir_pending = False
        self._lock = anyio.Lock()
        # Persistent policy while no run owns this backend (unclaimed `_SuppliedBackend`): close after each op.
        self._close_after_operation = False
        # One-shot deferred close set by an overlapping `aclose()` while operations are in flight.
        self._deferred_close = False
        self._operations = 0

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._ref

    async def get_sandbox(self) -> SandboxClient:
        """Return the sandbox's `SandboxClient`, for features the workspace API does not cover, such as snapshots.

        On a backend with no sandbox yet this creates one, or attaches to the one `ref` names and resumes it.
        Attaching to a sandbox that no longer exists raises `WorkspaceUnavailableError`; nothing is created in its
        place. The returned client shares this backend's connection, so it stays valid until the run ends or `aclose()`
        is called; pass `client=` to share a connection across runs or after a run ends.
        """
        if self._client is None and self._close_after_operation:
            raise UserError(
                'Cannot return a live SandboxClient after the run closed its connection; pass `client=` to '
                '`AzureContainerAppsSandbox`, or create an attached backend with `capability.backend(ref)` and close '
                'it with `aclose()`.'
            )
        async with self._operation():
            return await self._acquire()

    async def aclose(self) -> None:
        """Close the `SandboxGroupClient` this backend opened for itself.

        A client passed as `client=` is left alone, and the sandbox keeps running until it suspends. A later operation
        opens a new client and attaches by `ref`. `AzureContainerAppsSandbox` calls this when the run that used the
        backend ends.
        """
        if self._owned is None or not running_on_asyncio():
            return
        if self._operations:
            # An operation in flight, such as a cancelled command still being stopped, needs the client: the last
            # one to finish closes it once.
            self._deferred_close = True
            return
        # Detached synchronously before any `await`, so a concurrently starting operation opens a fresh client
        # instead of racing teardown of this one.
        owned = self._detach_client()
        assert owned is not None
        await run_to_completion(owned.close)

    def _detach_client(self) -> _OwnedClient | None:
        """Forget the owned client and the sandbox client built on it; a later operation attaches by `ref` again."""
        owned, self._owned = self._owned, None
        self._sandbox = None
        self._ready = False
        self._last_used = None
        self._resolved_working_dir = None
        self._deferred_close = False
        return owned

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None]:
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            should_close = self._close_after_operation or self._deferred_close
            if self._operations == 0 and should_close and self._owned is not None:
                # Detached before any await, so an operation starting meanwhile opens its own client.
                owned = self._detach_client()
                assert owned is not None
                await run_to_completion(owned.close)

    async def _acquire(self) -> SandboxClient:
        """The client of a running sandbox, creating, attaching, or resuming it as needed."""
        require_asyncio(_ASYNCIO_ONLY)
        async with self._lock:
            if not self._ready:
                with lifecycle_span(self, PROVIDER, attach=self._ref is not None):
                    sandbox = await self._start_sandbox()
            else:
                sandbox = self._sandbox
                ref = self._ref
                assert sandbox is not None and ref is not None
                if self._last_used is None or time.monotonic() - self._last_used >= self._auto_suspend_seconds:
                    await self._wait_until_running(sandbox, ref.id)
                    self._last_used = time.monotonic()
                await self._make_pending_working_dir(sandbox)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return sandbox

    async def _start_sandbox(self) -> SandboxClient:
        group = self._client
        if group is None:
            if self._owned is None:
                self._owned = await _OwnedClient.open()
            group = self._owned.client
        if (ref := self._ref) is None:
            # Creation finishes even if the caller is cancelled, so the sandbox is recorded once Azure answers;
            # bounded by `_CREATE_TIMEOUT` with SDK retries disabled.
            ref = await run_to_completion(lambda: self._create(group))
        sandbox = self._sandbox
        if sandbox is None:
            sandbox = self._sandbox = group.get_sandbox_client(ref.id)
        await self._wait_until_running(sandbox, ref.id)
        self._ready = True
        self._last_used = time.monotonic()
        await self._make_pending_working_dir(sandbox)
        return sandbox

    async def _with_running_sandbox(self, fn: Callable[[SandboxClient], Awaitable[_T]]) -> _T:
        """Run `fn` against a running sandbox, resuming and retrying once if Azure reports it is not running."""
        sandbox = await self._acquire()
        try:
            result = await fn(sandbox)
        except _NotRunning:
            async with self._lock:
                self._last_used = None
            sandbox = await self._acquire()
            try:
                result = await fn(sandbox)
            except _NotRunning as error:
                raise WorkspaceError(
                    f'The Azure Container Apps sandbox {sandbox.sandbox_id!r} is not running.'
                ) from error
        self._last_used = time.monotonic()
        return result

    async def _find_created_sandbox(self, group: SandboxGroupClient, create_name: str) -> SandboxClient | None:
        """Look up a non-terminal sandbox created with `create_name`; lookup failures propagate instead of duplicating."""
        try:
            async for existing in group.list_sandboxes(labels={'pydantic-ai-create': create_name}):
                raw_state = existing.state.value if isinstance(existing.state, Enum) else existing.state
                if existing.id and (raw_state or '').lower() not in _TERMINAL_STATES:
                    return group.get_sandbox_client(existing.id)
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        return None

    async def _create(self, group: SandboxGroupClient) -> WorkspaceRef:
        """Create a sandbox; a request Azure refuses, such as an unknown image, is `WorkspaceUnavailableError`."""
        sandbox: SandboxClient | None = None
        if self._snapshot_id is None:
            reconcile = self._create_ambiguous or workspace_create_token() is not None
            self._create_name = self._create_name or new_create_name()
            if reconcile:
                sandbox = await self._find_created_sandbox(group, self._create_name)
        if sandbox is None:
            sandbox = await self._post_create(group)
        self._create_ambiguous = False
        self._ref = ref = WorkspaceRef(provider=PROVIDER, id=sandbox.sandbox_id)
        self._sandbox = sandbox
        self._working_dir_pending = self._working_dir is not None
        # Logged at creation, so the id can be found whatever ends the run before it is stored.
        logger.info('Created Azure Container Apps sandbox %s', sandbox.sandbox_id)
        return ref

    async def _post_create(self, group: SandboxGroupClient) -> SandboxClient:
        kwargs: dict[str, object] = {
            'disk': self._disk,
            'disk_id': self._disk_id,
            'snapshot_id': self._snapshot_id,
            'retry_total': 0,
        }
        if self._snapshot_id is None:
            assert self._create_name is not None
            kwargs.update(
                cpu=self._cpu,
                memory=self._memory,
                auto_suspend_seconds=self._auto_suspend_seconds,
                auto_suspend_mode=self._auto_suspend_mode,
                labels={'pydantic-ai-create': self._create_name},
            )
        try:
            with anyio.fail_after(_CREATE_TIMEOUT):
                return await group.create_sandbox(**kwargs)  # pyright: ignore[reportArgumentType]
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        except HttpResponseError as error:
            # A 4xx is a refusal no retry can fix; throttling and server errors stay transient.
            status = error.status_code
            if status is None or status == 429 or not 400 <= status < 500:
                self._create_ambiguous = True
                raise
            raise WorkspaceUnavailableError(
                f'Could not create an Azure Container Apps sandbox: {error.message}'
            ) from error
        except (TimeoutError, ServiceRequestError, ServiceResponseError):
            self._create_ambiguous = True
            raise

    async def _poll_state(self, sandbox: SandboxClient, sandbox_id: str, remaining: float) -> tuple[str, object]:
        try:
            info = await sandbox.get(retry_total=0, read_timeout=min(_REQUEST_TIMEOUT, remaining))
        except ResourceNotFoundError as error:
            raise WorkspaceUnavailableError(_gone_message(sandbox_id)) from error
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        raw_state = info.state.value if isinstance(info.state, Enum) else info.state
        return (raw_state or '').lower(), raw_state

    async def _resume_sandbox(self, sandbox: SandboxClient, sandbox_id: str, remaining: float) -> bool:
        """Resume a stopped/suspended sandbox; returns `False` if it raced into a transitional state and needs polling."""
        try:
            await sandbox.ensure_running(timeout=max(1, int(remaining)))
            return True
        except ResourceNotFoundError as error:
            raise WorkspaceUnavailableError(_gone_message(sandbox_id)) from error
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        except RuntimeError as error:
            # A concurrent resume or stop can move the sandbox into Creating/Starting/Stopping between our GET
            # and `ensure_running`'s GET; keep polling under the same deadline when that happens.
            if any(f"'{state}'" in str(error).lower() for state in _TRANSITIONAL_STATES):
                return False
            raise WorkspaceUnavailableError(f'{_gone_message(sandbox_id)} Azure reported: {error}') from error

    async def _wait_until_running(self, sandbox: SandboxClient, sandbox_id: str) -> None:
        """Wait for a sandbox to reach Running, waiting out Creating/Stopping and resuming Stopped/Suspended ones."""
        deadline = time.monotonic() + _LIFECYCLE_TIMEOUT
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f'Azure Container Apps sandbox {sandbox_id!r} did not reach Running within {_LIFECYCLE_TIMEOUT}s.'
                )
            state, raw_state = await self._poll_state(sandbox, sandbox_id, remaining)
            if state == 'running':
                return
            if state in _TERMINAL_STATES:
                raise WorkspaceUnavailableError(f'{_gone_message(sandbox_id)} Azure reported state {raw_state!r}.')
            if state in _RESUMABLE_STATES and await self._resume_sandbox(sandbox, sandbox_id, remaining):
                return
            if state not in _TRANSITIONAL_STATES and state not in _RESUMABLE_STATES:
                raise WorkspaceUnavailableError(
                    f'{_gone_message(sandbox_id)} Azure reported unexpected state {raw_state!r}.'
                )
            await anyio.sleep(min(_STATE_POLL_INTERVAL, max(0.0, deadline - time.monotonic())))

    async def _make_pending_working_dir(self, sandbox: SandboxClient) -> None:
        if not self._working_dir_pending:
            return
        # A caller cancelled during creation stops here; the next operation makes the directory.
        await anyio.lowlevel.checkpoint_if_cancelled()
        try:
            await self._make_working_dir(sandbox)
        except _NotRunning:
            assert self._ref is not None
            await self._wait_until_running(sandbox, self._ref.id)
            try:
                await self._make_working_dir(sandbox)
            except _NotRunning as error:
                raise WorkspaceError(
                    f'The Azure Container Apps sandbox {sandbox.sandbox_id!r} is not running.'
                ) from error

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

    async def _exec(self, sandbox: SandboxClient, line: str, *, retry_total: int = 0) -> ExecResult:
        """Run one of the backend's own short commands, its HTTP errors mapped to the protocol's."""
        async with self._mapped_errors(sandbox, None):
            return await sandbox.exec(line, read_timeout=_REQUEST_TIMEOUT, retry_total=retry_total)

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
        sandbox itself is gone. A 409 reporting a non-running sandbox triggers a resume retry. Another 4xx on a file
        call is the builtin `OSError` its message names, or a `WorkspaceError`. Throttling, server errors and
        transport failures propagate unchanged, as transient.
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
            if _is_not_running_error(error):
                raise _NotRunning from error
            message = error.message or str(error)
            if path is not None and (builtin := _path_error(message, path)) is not None:
                raise builtin from error
            raise WorkspaceError(f'The Azure Container Apps sandbox refused the request: {message}') from error

    async def _sandbox_exists(self, sandbox: SandboxClient) -> bool:
        """Whether the sandbox is still there; auth and transport/server failures propagate instead of hiding."""
        try:
            await sandbox.get(retry_total=0, read_timeout=_REQUEST_TIMEOUT)
        except ResourceNotFoundError:
            return False
        except ClientAuthenticationError as error:
            raise _auth_error(error) from error
        return True

    async def working_dir(self) -> str:
        """The canonical absolute directory commands start in, resolved once per attachment with `pwd -P`."""
        async with self._operation():
            if self._resolved_working_dir is None:

                async def resolve(sandbox: SandboxClient) -> str:
                    result = await self._exec(sandbox, self._in_working_dir('pwd -P'))
                    printed = result.stdout.removesuffix('\n')
                    if result.exit_code != 0 or not posixpath.isabs(printed):
                        raise WorkspaceError(
                            f'Could not determine the working directory of Azure Container Apps sandbox '
                            f'{sandbox.sandbox_id}: `pwd -P` exited {result.exit_code} and printed {result.stdout!r}.'
                        )
                    return printed

                self._resolved_working_dir = await self._with_running_sandbox(resolve)
            return self._resolved_working_dir

    def _in_working_dir(self, line: str) -> str:
        if self._working_dir is None:
            return line
        return f'cd -- {shlex.quote(self._working_dir)} && {line}'

    def _for_path(self, path: str, line: str) -> str:
        """Prefix `cd` only for relative paths; protocol paths are already absolute."""
        return line if posixpath.isabs(path) else self._in_working_dir(line)

    def _build_launch_command(
        self, argv: Sequence[str], *, shell: bool, env: Mapping[str, str] | None, directory: str
    ) -> str:
        merged_env = {**self._env, **(env or {})}
        assignments = [f'{name}={value}' for name, value in merged_env.items()]
        # When running a direct executable without `=` or leading `-` in argv[0], `env` execs it directly so
        # non-identifier env var names (like `sample-key`) survive without `/bin/sh` stripping them.
        if not shell and argv and '=' not in argv[0] and not argv[0].startswith('-'):
            job = ['env', '--', *assignments, *argv]
        else:
            job = ['env', '--', *assignments, '/bin/sh', '-c', EXEC_SCRIPT, 'sh', *argv]
        quoted = shlex.quote(directory)
        # A missing working directory is recorded as the status, for `_result` to report.
        cd = (
            ''
            if self._working_dir is None
            else f'cd -- {shlex.quote(self._working_dir)} || {{ echo {_NO_WORKING_DIR} > {quoted}/rc; exit 0; }}; '
        )
        # `setsid` makes the job a process group the stop can kill; without it, the stop would kill only the job's
        # wrapper and leave the command running, so a custom image without it is refused before anything starts.
        return (
            f'command -v setsid >/dev/null 2>&1 || {{ echo {shlex.quote(_NO_SETSID)} >&2; exit 1; }}; '
            f'mkdir -m 700 -- {quoted} || exit 1; {cd}'
            f'setsid /bin/sh -c {shlex.quote(_JOB)} sh {quoted} {shlex.join(job)} </dev/null >/dev/null 2>&1 &'
        )

    async def _send_launch(self, sandbox: SandboxClient, launch: str) -> None:
        result = await self._exec(sandbox, launch, retry_total=0)
        if result.exit_code != 0:
            raise WorkspaceError(
                f'Could not start the command in Azure Container Apps sandbox {sandbox.sandbox_id}: '
                f'{result.stderr.strip()}'
            )

    async def _launch_with_resume(self, sandbox: SandboxClient, launch: str) -> SandboxClient:
        """Send launch shielded per attempt; keep any intervening resume cancellable before retrying."""
        try:
            await run_to_completion(lambda: self._send_launch(sandbox, launch))
            return sandbox
        except _NotRunning:
            await anyio.lowlevel.checkpoint_if_cancelled()
            async with self._lock:
                self._last_used = None
            sandbox = await self._acquire()
            await anyio.lowlevel.checkpoint_if_cancelled()
            try:
                await run_to_completion(lambda: self._send_launch(sandbox, launch))
            except _NotRunning as error:
                raise WorkspaceError(
                    f'The Azure Container Apps sandbox {sandbox.sandbox_id!r} is not running.'
                ) from error
            return sandbox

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
            if isinstance(command, str) and '\x00' in command:
                raise ValueError('command must not contain NUL bytes')
            argv = command_argv(command, shell)
            check_env(env)
            directory = f'/tmp/pydantic-ai-{uuid.uuid4().hex}'
            launch = self._build_launch_command(argv, shell=shell, env=env, directory=directory)
            # Acquiring the sandbox has its own bound; the timeout is the command's alone.
            sandbox = await self._acquire()
            partial = ('', '')
            started = False

            async def stop() -> None:
                nonlocal partial
                result = await sandbox.exec(_stop_script(directory), read_timeout=_STOP_GRACE, retry_total=0)
                partial = _decode_tails(result.stdout)

            status: str | None = None
            try:
                async with command_deadline(timeout, stop=stop, output=lambda: partial, grace=_STOP_GRACE):
                    sandbox = await self._launch_with_resume(sandbox, launch)
                    started = True
                    while status is None:
                        status = await self._wait(sandbox, directory)
                        self._last_used = time.monotonic()
                return await self._result(sandbox, directory, status)
            except BaseException:
                # If `_wait` failed with a non-timeout/non-cancel exception while the remote job was still
                # running, stop it so it does not leak as an orphan in the sandbox.
                if started and status is None:
                    await stop_shielded(stop, grace=_STOP_GRACE)
                raise
            finally:
                if started:
                    await stop_shielded(
                        lambda: self._exec(sandbox, shlex.join(['rm', '-rf', '--', directory])),
                        grace=_TEARDOWN_TIMEOUT,
                    )

    async def _wait(self, sandbox: SandboxClient, directory: str) -> str | None:
        """Wait up to `_WAIT_SECONDS` in the sandbox for the command to exit; its status line, or `None` if it runs.

        When the command has exited within the output limit, snapshots exact output bytes into `out.cap`/`err.cap`
        so a background process continuing to write cannot grow the file unboundedly before `read_file`.
        """
        quoted = shlex.quote(directory)
        polls = _WAIT_SECONDS * 10
        script = (
            f'D={quoted}; i=0; while [ ! -e "$D/rc" ] && [ -d "$D" ] && [ "$i" -lt {polls} ]; do '
            'sleep 0.1; i=$((i+1)); done; '
            '[ -d "$D" ] || { echo gone; exit 0; }; [ -e "$D/rc" ] || { echo running; exit 0; }; '
            'os=$(wc -c < "$D/out" 2>/dev/null || echo 0); os=$((os + 0)); '
            'es=$(wc -c < "$D/err" 2>/dev/null || echo 0); es=$((es + 0)); '
            f'if [ $((os + es)) -le {_MAX_OUTPUT_BYTES} ]; then '
            'if [ "$os" -gt 0 ]; then head -c "$os" "$D/out" > "$D/out.cap" || exit 1; fi; '
            'if [ "$es" -gt 0 ]; then head -c "$es" "$D/err" > "$D/err.cap" || exit 1; fi; fi; '
            'echo "done $(head -c 32 "$D/rc") $os $es"'
        )
        attempt = 0
        while True:
            try:
                result = await self._exec(sandbox, script, retry_total=0)
                break
            except Exception as error:
                if attempt < _WAIT_TRANSIENT_RETRIES and _is_transient_error(error):
                    attempt += 1
                    await anyio.sleep(0.5 * attempt)
                    continue
                raise
        if result.exit_code != 0:
            raise WorkspaceError(
                f'Could not snapshot command output in Azure Container Apps sandbox {sandbox.sandbox_id}: '
                f'{result.stderr.strip()}'
            )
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
        stdout = (
            b''
            if out_size == 0
            else await self._call(
                sandbox,
                f'{directory}/out.cap',
                lambda: sandbox.read_file(f'{directory}/out.cap', read_timeout=_REQUEST_TIMEOUT, retry_total=0),
            )
        )
        stderr = (
            b''
            if err_size == 0
            else await self._call(
                sandbox,
                f'{directory}/err.cap',
                lambda: sandbox.read_file(f'{directory}/err.cap', read_timeout=_REQUEST_TIMEOUT, retry_total=0),
            )
        )
        return CommandResult(
            exit_code=exit_code,
            stdout=stdout[:out_size].decode(errors='replace'),
            stderr=stderr[:err_size].decode(errors='replace'),
        )

    async def _resolve(self, sandbox: SandboxClient, path: str) -> FileInfo:
        """`stat_file` of `path`, following up to `_MAX_SYMLINKS` symlinks; a loop is `OSError`."""
        current = path
        for _ in range(_MAX_SYMLINKS + 1):
            info = await self._call(
                sandbox, path, lambda: sandbox.stat_file(current, read_timeout=_REQUEST_TIMEOUT, retry_total=0)
            )
            target = info.symbolic_link_target
            if not info.is_symbolic_link or target is None:
                return info
            current = target if posixpath.isabs(target) else posixpath.join(posixpath.dirname(current), target)
        raise OSError(f'Too many levels of symbolic links in the Azure Container Apps sandbox: {path!r}')

    async def _resolve_symlink_target(self, sandbox: SandboxClient, path: str) -> str | None:
        """If `path` is a symlink, follow up to `_MAX_SYMLINKS` links (including dangling targets) and return the path."""
        current = path
        followed = False
        for _ in range(_MAX_SYMLINKS + 1):
            try:
                info = await self._call(
                    sandbox, path, lambda: sandbox.stat_file(current, read_timeout=_REQUEST_TIMEOUT, retry_total=0)
                )
            except FileNotFoundError:
                return current if followed else None
            target = info.symbolic_link_target
            if not info.is_symbolic_link or target is None:
                return current if followed else None
            followed = True
            current = target if posixpath.isabs(target) else posixpath.join(posixpath.dirname(current), target)
        raise OSError(f'Too many levels of symbolic links in the Azure Container Apps sandbox: {path!r}')

    async def read_bytes(self, path: str) -> bytes:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> bytes:
                info = await self._resolve(sandbox, path)
                if info.is_directory:
                    raise IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {path!r}')
                # The file API reports no file type, and a FIFO or a device reads as an empty file: reading a FIFO
                # would wait for a writer, and `/dev/zero` would never end. Only the shell can tell them apart.
                if (
                    info.size == 0
                    and (await self._exec(sandbox, self._for_path(path, f'[ -f {shlex.quote(path)} ]'))).exit_code != 0
                ):
                    raise OSError(f'Not a regular file in the Azure Container Apps sandbox: {path!r}')
                return await self._call(
                    sandbox, path, lambda: sandbox.read_file(path, read_timeout=_REQUEST_TIMEOUT, retry_total=0)
                )

            return await self._with_running_sandbox(op)

    async def write_bytes(self, path: str, data: bytes) -> None:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> None:
                try:
                    await self._write(sandbox, path, data)
                    return
                except OSError as error:
                    # Only resolve symlinks when the file API specifically rejected a symlink target.
                    target = (
                        await self._resolve_symlink_target(sandbox, path)
                        if 'symbolic links' in str(error).lower()
                        else None
                    )
                    if target is None:
                        cause = await self._classify_write_failure(sandbox, path, shown=path)
                        if cause is not None:
                            raise cause from None
                        raise error
                except (WorkspaceError, ServiceRequestError):
                    # A directory/non-directory refusal or a FIFO (where the service drops the connection) is
                    # classified via the shell; unrelated failures and real network errors keep their original error.
                    cause = await self._classify_write_failure(sandbox, path, shown=path)
                    if cause is not None:
                        raise cause from None
                    raise
                # A symlink as the last component, which the file API refuses to write through: write where it leads,
                # once, reporting any failure with the path the caller gave.
                try:
                    await self._write(sandbox, target, data, shown=path)
                except (OSError, WorkspaceError, ServiceRequestError):
                    cause = await self._classify_write_failure(sandbox, target, shown=path)
                    if cause is not None:
                        raise cause from None
                    raise

            await self._with_running_sandbox(op)

    async def _write(self, sandbox: SandboxClient, path: str, data: bytes, *, shown: str | None = None) -> None:
        # Streamed: aiohttp warns that sending a large `bytes` body at once can hold up the event loop. The SDK's
        # annotation says `str | bytes`, but it passes any other body to the generated operation, which takes a stream.
        body = io.BytesIO(data)
        await self._call(
            sandbox,
            shown or path,
            lambda: sandbox.write_file(
                path,
                body,  # pyright: ignore[reportArgumentType]
                create_dirs=True,
                read_timeout=_REQUEST_TIMEOUT,
                retry_total=0,
            ),
        )

    async def _classify_write_failure(self, sandbox: SandboxClient, path: str, *, shown: str) -> OSError | None:
        """Why writing `path` failed, as the local backend reports it for `shown`, or `None` if unknown."""
        quoted = shlex.quote(path)
        script = self._for_path(
            path,
            f'p={quoted}; [ -d "$p" ] && exit 21; d=$(dirname -- "$p"); '
            'while [ "$d" != / ] && [ "$d" != . ]; do [ -e "$d" ] && { [ -d "$d" ] || exit 20; break; }; '
            'd=$(dirname -- "$d"); done; [ -e "$p" ] && [ ! -f "$p" ] && exit 23; exit 0',
        )
        try:
            result = await self._exec(sandbox, script)
        except Exception:
            return None
        if result.exit_code == 21:
            return IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {shown!r}')
        if result.exit_code == 20:
            return NotADirectoryError(f'Not a directory in the Azure Container Apps sandbox: {shown!r}')
        if result.exit_code == 23:
            return OSError(f'Not a regular file in the Azure Container Apps sandbox: {shown!r}')
        return None

    async def stat(self, path: str) -> FileEntry:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> FileEntry:
                info = await self._resolve(sandbox, path)
                return FileEntry(
                    name=posixpath.basename(path.rstrip('/')) or path,
                    path=path,
                    is_dir=info.is_directory,
                    size=None if info.is_directory else info.size,
                )

            return await self._with_running_sandbox(op)

    async def _resolve_symlink_entry(self, sandbox: SandboxClient, entry_path: str) -> FileInfo | None:
        """Follow a symlink entry in `list_dir`; returns `None` for dangling, non-directory-parent, or looping links."""
        try:
            return await self._resolve(sandbox, entry_path)
        except (FileNotFoundError, NotADirectoryError):
            return None
        except OSError as error:
            if 'symbolic links' in str(error).lower():
                return None
            raise

    async def _resolve_symlinks(
        self,
        sandbox: SandboxClient,
        directory: str,
        symlinks: Sequence[tuple[int, FileInfo]],
        resolved: list[FileEntry | None],
    ) -> None:
        failures: list[Exception | None] = [None] * len(resolved)
        limit = anyio.Semaphore(16)

        async def resolve(index: int, entry: FileInfo) -> None:
            entry_path = posixpath.join(directory, entry.name)
            async with limit:
                try:
                    target = await self._resolve_symlink_entry(sandbox, entry_path)
                except Exception as error:
                    # Keep provider/auth/transient exceptions out of ExceptionGroup.
                    failures[index] = error
                    return
            is_dir = target is not None and target.is_directory
            size = None if target is None or is_dir else target.size
            resolved[index] = FileEntry(name=entry.name, path=entry_path, is_dir=is_dir, size=size)

        async with anyio.create_task_group() as group:
            for index, entry in symlinks:
                group.start_soon(resolve, index, entry)
        for error in failures:
            if error is not None:
                raise error

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> Sequence[FileEntry]:
                info = await self._resolve(sandbox, path)
                if not info.is_directory:
                    raise NotADirectoryError(f'Not a directory in the Azure Container Apps sandbox: {path!r}')
                listing = await self._call(
                    sandbox, path, lambda: sandbox.list_files(path, read_timeout=_REQUEST_TIMEOUT, retry_total=0)
                )
                entries = [entry for entry in listing.entries if entry.name not in ('.', '..')]
                resolved: list[FileEntry | None] = [None] * len(entries)
                symlinks: list[tuple[int, FileInfo]] = []
                for index, entry in enumerate(entries):
                    entry_path = posixpath.join(path, entry.name)
                    if entry.is_symbolic_link:
                        symlinks.append((index, entry))
                    else:
                        is_dir = entry.is_directory
                        resolved[index] = FileEntry(
                            name=entry.name, path=entry_path, is_dir=is_dir, size=None if is_dir else entry.size
                        )
                if symlinks:
                    await self._resolve_symlinks(sandbox, path, symlinks, resolved)
                return [entry for entry in resolved if entry is not None]

            return await self._with_running_sandbox(op)

    async def make_dir(self, path: str) -> None:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> None:
                result = await self._exec(sandbox, self._for_path(path, shlex.join(['mkdir', '-p', '--', path])))
                if result.exit_code != 0:
                    raise _path_error(result.stderr, path) or WorkspaceError(
                        f'Could not create directory {path!r}: {result.stderr.strip()}'
                    )

            await self._with_running_sandbox(op)

    async def remove(self, path: str) -> None:
        async with self._operation():
            # The removal is recursive, so refuse the working directory and its ancestors, like the built-in
            # backends. Pin the physical parent, verify the root guard, and delete `./<leaf>` relative to that same
            # directory in one shell request so a concurrent symlink swap cannot redirect the delete.
            root = await self.working_dir()

            async def op(sandbox: SandboxClient) -> None:
                quoted = shlex.quote(path)
                root_quoted = shlex.quote(root)
                parent_expr = shlex.quote(posixpath.dirname(path) or '.')
                leaf = posixpath.basename(path)
                # Normalize both sides identically in the shell so non-ASCII paths (e.g. `/tmp/Équipe`) match
                # consistently on both sides of the guard.
                guard = (
                    f'rf=$(printf "%s" {root_quoted} | tr "A-Z" "a-z"); '
                    'tf=$(printf "%s" "$target" | tr "A-Z" "a-z"); '
                    'case "$tf" in /|"$rf") exit 3;; esac; '
                    'case "$rf" in "${tf%/}"/*) exit 3;; esac; '
                )
                if leaf in ('', '.', '..'):
                    script = (
                        f'[ -e {quoted} ] || [ -L {quoted} ] || exit 2; '
                        f'cd -- {quoted} 2>/dev/null || exit 1; target=$(pwd -P); '
                        f'{guard}cd / && rm -rf -- "$target"'
                    )
                else:
                    quoted_leaf = shlex.quote(leaf)
                    script = (
                        f'cd -- {parent_expr} 2>/dev/null || exit 2; '
                        f'[ -e "./"{quoted_leaf} ] || [ -L "./"{quoted_leaf} ] || exit 2; '
                        f'phys=$(pwd -P); target="${{phys%/}}/"{quoted_leaf}; '
                        f'{guard}rm -rf -- "./"{quoted_leaf}'
                    )
                result = await self._exec(sandbox, self._for_path(path, script))
                if result.exit_code == 2:
                    raise _not_found(path)
                if result.exit_code == 3:
                    raise ValueError('cannot remove the workspace root or its ancestor')
                if result.exit_code != 0:
                    raise _path_error(result.stderr, path) or WorkspaceError(
                        f'Could not remove {path!r}: {result.stderr.strip()}'
                    )

            await self._with_running_sandbox(op)

    async def exists(self, path: str) -> bool:
        async with self._operation():

            async def op(sandbox: SandboxClient) -> bool:
                quoted = shlex.quote(path)
                result = await self._exec(
                    sandbox, self._for_path(path, f'if [ -e {quoted} ]; then printf 1; else printf 0; fi')
                )
                if result.exit_code != 0 or result.stdout not in ('0', '1'):
                    raise WorkspaceError(
                        f'Could not check whether {path!r} exists in Azure Container Apps sandbox '
                        f'{sandbox.sandbox_id}: {result.stderr.strip() or result.stdout!r}'
                    )
                return result.stdout == '1'

            return await self._with_running_sandbox(op)


def _stop_script(directory: str) -> str:
    """Stop the command's process group unless it has exited, print the tail of its output, and remove its files.

    Writes `$D/stop` first so a launcher that has not started the command yet exits without running it. One that has
    just started gets up to 5 seconds to record its PID. The PID is killed only while its start time matches the
    recorded one (rechecked before SIGKILL, while the supervisor stays alive trapping SIGTERM), so a PID reused by
    another process is left alone.
    """
    quoted = shlex.quote(directory)
    return (
        f'{_IDENTIFY}D={quoted}; [ -d "$D" ] || exit 0; : > "$D/stop"; i=0; '
        'while [ ! -s "$D/pid" ] && [ ! -e "$D/rc" ] && [ "$i" -lt 50 ]; do sleep 0.1; i=$((i+1)); done; '
        'if [ ! -e "$D/rc" ] && [ -s "$D/pid" ]; then read p t < "$D/pid"; '
        'if [ -n "$t" ] && [ "$(_pydantic_ai_start "$p")" = "$t" ]; then '
        'kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null; sleep 0.1; '
        'if [ "$(_pydantic_ai_start "$p")" = "$t" ]; then '
        'kill -KILL -"$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null; fi; fi; fi; '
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
