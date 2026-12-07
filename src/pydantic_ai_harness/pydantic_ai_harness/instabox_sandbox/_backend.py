"""An [InstaBox](https://instabox.sh) cloud sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK behavior verified against `instabox-sdk` 0.5.16:

- `instabox.Client` is a synchronous `httpx.Client` wrapper reading `INSTABOX_API_KEY` and
  `INSTABOX_API_URL` (default `https://api.instabox.sh`). Missing credentials raise
  `AuthenticationError(code='missing_api_key')`. Every SDK call runs in a worker thread via
  `anyio.to_thread.run_sync`.
- `machines.create(..., wait=True)` creates a sandbox (default template `agent-browser`, or the GPU
  type's default template when `gpu` is set) and waits until it is running and ready.
- `machines.exec` takes either a shell string (`bash -lc`) or an argv sequence (no shell), with an
  integer `timeout` capped at 600 seconds and output capped at 1 MiB (`ExecResult.truncated`).
- Executing on a paused or stopped sandbox raises `ConflictError(code='machine_not_running')`;
  `machines.ensure_running` starts or resumes it and waits until ready.
- `machines.delete(..., confirm=machine_id, wait=True)` deletes the sandbox permanently.
- `files.read_bytes` and `files.write` stream arbitrary binary files up to 5 GiB over the API's
  file routes; writes follow symlinks and create missing parent directories when `parents=True`.
"""

from __future__ import annotations

import logging
import math
import os
import posixpath
import shlex
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, TypeVar

import anyio
import anyio.lowlevel
import anyio.to_thread
import httpx

from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    SupportsRealpath,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai.workspaces.workspace import _ShellFilesystem  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness._workspace_provider import (
    EXEC_SCRIPT,
    absolute_path,
    check_env,
    check_provider,
    check_timeout,
    command_argv,
    command_deadline,
    run_to_completion,
    running_on_asyncio,
    safe_credential_reason,
)

if TYPE_CHECKING:
    from instabox import Client, ExecResult, Machine

    from pydantic_ai.workspaces import WorkspaceCommand

__all__ = ('InstaboxSandboxBackend',)

try:
    import instabox
except ImportError as _import_error:
    raise ImportError('Install `pydantic-ai-harness[instabox]` to use InstaboxSandbox.') from _import_error

_T = TypeVar('_T')

_AUTH_MESSAGE = (
    'InstaBox rejected the credentials. Set INSTABOX_API_KEY, or pass a configured `instabox.Client` as `client=`.'
)
_MISSING_CREDENTIALS_MESSAGE = (
    'No InstaBox credentials found. Set INSTABOX_API_KEY, or pass a configured `instabox.Client` as `client=`.'
)
_OUTPUT_LIMIT_MESSAGE = (
    'InstaBox command output exceeded the 1 MiB limit; redirect it to a file and read part of it instead'
)
_NAME_PREFIX = 'pydantic-ai-'
_LIFECYCLE_TIMEOUT = 120.0
_REQUEST_TIMEOUT = 30
_TEARDOWN_TIMEOUT = 30.0
_MAX_EXEC_TIMEOUT = 600
_MAX_OUTPUT_BYTES = 1024 * 1024
_MAX_FILE_READ_BYTES = 10 * 1024 * 1024
_OUTPUT_PREVIEW_BYTES = 64 * 1024
_DEAD_STATES = frozenset({'deleted', 'deleting', 'error'})

logger = logging.getLogger(__name__)


def _check_ref(ref: WorkspaceRef) -> None:
    """Raise `ValueError` unless `ref` names an InstaBox sandbox."""
    check_provider(ref, 'instabox')
    if not ref.id.strip():
        raise ValueError('InstaBox workspace ref id cannot be empty')


def _check_metadata(metadata: Mapping[str, str] | None) -> None:
    """Raise `TypeError` unless `metadata` is `None` or maps strings to strings."""
    if metadata is None:
        return
    if not isinstance(metadata, Mapping) or any(
        type(key) is not str or type(value) is not str for key, value in metadata.items()
    ):
        raise TypeError('metadata keys and values must be strings')


def _check_int(name: str, value: int | None, *, minimum: int) -> None:
    """Raise `ValueError` unless `value` is `None` or an integer (not bool) of at least `minimum`."""
    if value is None:
        return
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer of at least {minimum} or None, got {value!r}.')


def _validate_api_key(api_key: str) -> None:
    """Reject header-illegal credentials before httpx can echo them in a protocol error."""
    if any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in api_key):
        raise WorkspaceUnavailableError(f'API key is malformed. {_AUTH_MESSAGE}') from None


def _validate_client_key(client: Client) -> None:
    """Reject a caller-supplied client carrying a header-illegal API key before any request."""
    api_key = getattr(client, '_api_key', None)
    if isinstance(api_key, str):
        _validate_api_key(api_key)


def _new_client() -> Client:
    """Open an `instabox.Client` from `INSTABOX_API_KEY` / `INSTABOX_API_URL`."""
    api_key = os.environ.get('INSTABOX_API_KEY')
    if api_key:
        _validate_api_key(api_key)
    try:
        return instabox.Client()
    except instabox.AuthenticationError as error:
        if error.code == 'missing_api_key':
            raise WorkspaceUnavailableError(_MISSING_CREDENTIALS_MESSAGE) from error
        raise WorkspaceUnavailableError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}') from None


async def _run_shielded(call: Callable[[], Awaitable[_T]]) -> _T:
    """Await `call` shielded from cancellation on both asyncio and Trio."""
    if running_on_asyncio():
        return await run_to_completion(call)
    result: list[_T] = []
    with anyio.CancelScope(shield=True):
        result.append(await call())
    return result[0]


async def _close_quietly(client: Client) -> None:
    """Close an owned `instabox.Client`, bounded and shielded; a failure is logged, not raised."""
    with anyio.move_on_after(_TEARDOWN_TIMEOUT, shield=True) as deadline:
        try:
            await anyio.to_thread.run_sync(client.close, abandon_on_cancel=True)
        except Exception as error:
            logger.warning('Could not close the InstaBox API client: %r', error)
    if deadline.cancelled_caught:
        logger.warning('Closing the InstaBox API client did not complete within %ss.', _TEARDOWN_TIMEOUT)


def _gone_message(machine_id: str) -> str:
    return (
        f"The InstaBox sandbox {machine_id!r} is no longer available. Pass `workspace='new'` to start a fresh sandbox."
    )


def _credentials_rejected(error: Exception) -> bool:
    return isinstance(error, (instabox.AuthenticationError, instabox.PermissionDeniedError))


def _check_machine_state(machine_id: str, machine: Machine) -> None:
    """Raise `WorkspaceUnavailableError` if the sandbox is deleted, deleting, or errored."""
    if machine.state in _DEAD_STATES:
        detail = f' ({machine.last_error.message})' if machine.last_error and machine.last_error.message else ''
        raise WorkspaceUnavailableError(
            f'The InstaBox sandbox {machine_id!r} is in state {machine.state!r}{detail}. '
            "Pass `workspace='new'` to start a fresh sandbox."
        )


def _translate(error: Exception, context: str, *, machine_id: str | None = None) -> Exception:
    """Map an InstaBox SDK error onto the failures the workspace protocol promises.

    Transient failures (`RateLimitError`, `ServerError`, `APIConnectionError`) propagate unchanged
    so durable execution engines can retry them.
    """
    if _credentials_rejected(error):
        return WorkspaceUnavailableError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}')
    if isinstance(error, instabox.NotFoundError):
        if machine_id is not None:
            return WorkspaceUnavailableError(_gone_message(machine_id))
        return WorkspaceUnavailableError(f'{context}: {error}')
    if isinstance(error, (instabox.BadRequestError, instabox.ConflictError, instabox.OperationFailedError)):
        return WorkspaceError(f'{context}: {error}')
    if isinstance(error, instabox.APIError) and error.code in ('machine_deleted', 'machine_deleting', 'machine_error'):
        return WorkspaceUnavailableError(_gone_message(machine_id) if machine_id else f'{context}: {error}')
    return error


async def _probe(client: Client, machine_id: str) -> WorkspaceUnavailableError | None:
    """Return `WorkspaceUnavailableError` if the sandbox was deleted or errored; inconclusive counts as running."""
    try:
        with anyio.fail_after(_REQUEST_TIMEOUT):
            machine = await anyio.to_thread.run_sync(client.machines.get, machine_id)
    except instabox.NotFoundError:
        return WorkspaceUnavailableError(_gone_message(machine_id))
    except Exception:
        return None
    if machine.state in _DEAD_STATES:
        return WorkspaceUnavailableError(_gone_message(machine_id))
    return None


@asynccontextmanager
async def _mapped_errors(
    context: str, *, client: Client | None = None, machine_id: str | None = None
) -> AsyncGenerator[None]:
    """Translate InstaBox SDK errors to workspace errors, probing the sandbox when an op fails."""
    try:
        yield
    except WorkspaceError:
        raise
    except Exception as error:
        translated = _translate(error, context, machine_id=machine_id)
        if client is not None and machine_id is not None and not isinstance(translated, WorkspaceUnavailableError):
            if (gone := await _probe(client, machine_id)) is not None:
                raise gone from error
        if translated is error:
            raise
        raise translated from error


def _sdk_timeout(timeout: float | None) -> int:
    """Clamp a command timeout to the integer range `[1, 600]` InstaBox `machines.exec` accepts."""
    if timeout is None:
        return _MAX_EXEC_TIMEOUT
    return max(1, min(_MAX_EXEC_TIMEOUT, math.ceil(timeout)))


def _wrap_command(argv: Sequence[str], *, cwd: str | None, marker: str, pid_file: str) -> list[str]:
    """Wrap `argv` in `/bin/sh -c` with missing-cwd detection, `EXEC_SCRIPT`, and pidfile tracking."""
    cwd_check = (
        ''
        if cwd is None
        else f'cd -- {shlex.quote(cwd)} 2>/dev/null || {{ printf %s {shlex.quote(marker)} >&2; exit 125; }}; '
    )
    inner_script = f'printf "%s %s" "$2" "$$" > "$1" 2>/dev/null; shift 2; {EXEC_SCRIPT}'
    outer_script = (
        f'{cwd_check}'
        f'_PYDANTIC_AI_PF={shlex.quote(pid_file)}; '
        f'/bin/sh -c {shlex.quote(inner_script)} sh "$_PYDANTIC_AI_PF" "$$" "$@" & '
        '_PYDANTIC_AI_PID=$!; '
        'wait "$_PYDANTIC_AI_PID"; '
        '_PYDANTIC_AI_RC=$?; '
        'rm -f -- "$_PYDANTIC_AI_PF" 2>/dev/null; '
        'exit "$_PYDANTIC_AI_RC"'
    )
    return ['/bin/sh', '-c', outer_script, 'sh', *argv]


def _stop_script(pid_file: str) -> str:
    """POSIX shell snippet that stops the command recorded in `pid_file` and removes `pid_file`."""
    quoted = shlex.quote(pid_file)
    return (
        f'if [ -f {quoted} ]; then '
        f'read -r _pg _p < {quoted} 2>/dev/null; '
        'if [ -n "$_p" ]; then '
        '_cur_pg=$(ps -o pgid= -p "$_p" 2>/dev/null | tr -d " "); '
        'if [ -n "$_pg" ] && [ "$_cur_pg" = "$_pg" ]; then '
        'kill -TERM -"$_pg" 2>/dev/null; '
        'sleep 0.1; '
        'kill -0 "$_p" 2>/dev/null && kill -KILL -"$_pg" 2>/dev/null; '
        'else '
        'kill -TERM "$_p" 2>/dev/null; '
        'sleep 0.1; '
        'kill -0 "$_p" 2>/dev/null && kill -KILL "$_p" 2>/dev/null; '
        'fi; '
        'fi; '
        f'rm -f -- {quoted} 2>/dev/null; '
        'fi'
    )


async def _find_created(client: Client, name: str) -> Machine | None:
    """Look up a sandbox created under `name` after a lost reply or follow-up GET error."""
    try:
        with anyio.fail_after(_REQUEST_TIMEOUT):
            return await anyio.to_thread.run_sync(client.machines.get, name, abandon_on_cancel=True)
    except Exception:
        return None


async def _delete_until_accepted(client: Client, machine_id: str) -> None:
    """Delete `machine_id`, retrying briefly if a creation/start operation is still in flight."""
    delay = 0.25
    while True:
        try:
            await anyio.to_thread.run_sync(
                partial(
                    client.machines.delete,
                    machine_id,
                    confirm=machine_id,
                    wait=True,
                    timeout=_LIFECYCLE_TIMEOUT,
                ),
                abandon_on_cancel=True,
            )
            return
        except instabox.ConflictError as error:
            if error.code != 'operation_conflict':
                raise
            await anyio.sleep(delay)
            delay = min(delay * 2, 2.0)


async def destroy_machine(client: Client | None, machine_id: str) -> None:
    """Delete an InstaBox sandbox by canonical id (`m_...`), whatever state it is in.

    A sandbox that no longer exists returns quietly; rejected credentials raise
    `WorkspaceUnavailableError`, like any other operation. Without `client`, one is opened from the
    environment and closed afterwards.

    Raises:
        ValueError: `machine_id` is empty or not a canonical `m_...` machine id.
        WorkspaceUnavailableError: Credentials are missing or rejected.
    """
    if not machine_id.strip():
        raise ValueError('InstaBox workspace ref id cannot be empty')
    if not machine_id.startswith('m_'):
        raise ValueError(f'InstaBox destroy requires a canonical machine id starting with "m_", got {machine_id!r}.')
    owned: Client | None = None
    if client is None:
        client = owned = await anyio.to_thread.run_sync(_new_client)
    else:
        _validate_client_key(client)
    try:
        with anyio.fail_after(_LIFECYCLE_TIMEOUT):
            try:
                await _delete_until_accepted(client, machine_id)
            except instabox.NotFoundError:
                return
            except instabox.InstaboxError as error:
                if _credentials_rejected(error):
                    raise WorkspaceUnavailableError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}') from error
                raise
    finally:
        if owned is not None:
            await _close_quietly(owned)


class InstaboxSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsRealpath):
    """An [InstaBox](https://instabox.sh) cloud sandbox as a Pydantic AI [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend].

    Commands run inside an isolated InstaBox VM, file reads and writes stream over the InstaBox
    file API, and directory and metadata operations run over POSIX shell helpers inside the same
    sandbox.

    Building one does no I/O. The first operation creates a sandbox named `pydantic-ai-` and 32 hex
    digits, or attaches to the one `ref` names, starting or resuming it as needed; `get_sandbox()`
    returns its `instabox.Machine` record. The backend does not stop or delete the sandbox; that is
    the application's job.

    Args:
        client: An `instabox.Client` to create or attach with. The caller owns closing it. Without
            one, the backend opens its own from `INSTABOX_API_KEY` on first use and closes it in
            `aclose()`.
        ref: Identity of an existing sandbox to attach to on first use.
        template: InstaBox template ID for a new sandbox (for example `'agent-browser'`, or
            `'id@version'`). When `None`, the SDK uses its default template (or the GPU type's
            default template when `gpu` is set). Cannot be combined with `snapshot_id`.
        snapshot_id: InstaBox snapshot ID a newly created sandbox boots from. Cannot be combined
            with `template`.
        vcpus: Number of vCPUs for a newly created sandbox; template default when `None`.
        mem_mib: Memory in MiB for a newly created sandbox; template default when `None`.
        persistent_disk_gib: Persistent `/data` disk size in GiB for a newly created sandbox;
            template default when `None`.
        org_id: InstaBox organization ID for a newly created sandbox; API key's default when `None`.
        metadata: Key-value metadata tags attached to a newly created sandbox.
        auto_suspend_after_seconds: Idle seconds before InstaBox pauses a newly created sandbox;
            `0` disables auto-suspend where allowed, and `None` uses the plan default.
        delete_after_seconds: Lifetime in seconds after which InstaBox deletes a newly created
            sandbox; `None` keeps it until you delete it.
        gpu: GPU request for a newly created sandbox, such as `'l4'` or `'h100:2'`.
        working_dir: Absolute directory commands start in and relative paths resolve against; the
            sandbox's default (`/data/home`) when `None`. Created on a new sandbox; an attached
            sandbox must already have it.
        env: Environment variables every command gets; a command's own `env` is layered on top.
            Nothing is read from the host environment.
    """

    def __init__(
        self,
        *,
        client: Client | None = None,
        ref: WorkspaceRef | None = None,
        template: str | None = None,
        snapshot_id: str | None = None,
        vcpus: int | None = None,
        mem_mib: int | None = None,
        persistent_disk_gib: int | None = None,
        org_id: str | None = None,
        metadata: Mapping[str, str] | None = None,
        auto_suspend_after_seconds: int | None = None,
        delete_after_seconds: int | None = None,
        gpu: str | None = None,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if ref is not None:
            _check_ref(ref)
        if template is not None and snapshot_id is not None:
            raise ValueError('pass either `template` or `snapshot_id`, not both')
        _check_int('vcpus', vcpus, minimum=1)
        _check_int('mem_mib', mem_mib, minimum=1)
        _check_int('persistent_disk_gib', persistent_disk_gib, minimum=1)
        _check_int('auto_suspend_after_seconds', auto_suspend_after_seconds, minimum=0)
        _check_int('delete_after_seconds', delete_after_seconds, minimum=1)
        _check_metadata(metadata)
        check_env(env)
        self._ref = ref
        self._client = client
        self._owns_client = client is None
        self._template = template
        self._snapshot_id = snapshot_id
        self._vcpus = vcpus
        self._mem_mib = mem_mib
        self._persistent_disk_gib = persistent_disk_gib
        self._org_id = org_id
        self._metadata = dict(metadata) if metadata is not None else None
        self._auto_suspend_after_seconds = auto_suspend_after_seconds
        self._delete_after_seconds = delete_after_seconds
        self._gpu = gpu
        self._working_dir = absolute_path('working_dir', working_dir)
        self._env = dict(env or {})
        self._missing_cwd_marker = f'pydantic-ai-missing-working-dir-{uuid.uuid4().hex}'
        self._create_name: str | None = None
        self._create_idempotency_key: str | None = None
        self._ready = False
        self._resolved_working_dir: str | None = None
        self._working_dir_pending = False
        self._shell = _ShellFilesystem(self)
        self._lock = anyio.Lock()
        self._close_after_operation = False
        self._pending_close = False
        self._operations = 0

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._ref

    async def get_sandbox(self) -> Machine:
        """Return the sandbox's current `instabox.Machine` record, creating or attaching on first use.

        Attaching by `ref` to a sandbox that no longer exists raises `WorkspaceUnavailableError`; it
        does not create a replacement.
        """
        async with self._operation():
            client, machine_id = await self._acquire()
            async with _mapped_errors('Could not read the InstaBox sandbox', client=client, machine_id=machine_id):
                machine = await anyio.to_thread.run_sync(client.machines.get, machine_id)
                _check_machine_state(machine_id, machine)
                return machine

    async def _acquire(self) -> tuple[Client, str]:
        """Return the API client and the ID of a running sandbox, creating or attaching on first use."""
        async with self._lock:
            if self._client is None:
                self._client = await anyio.to_thread.run_sync(_new_client)
            client = self._client
            _validate_client_key(client)
            if (ref := self._ref) is None:
                ref = await _run_shielded(lambda: self._create(client))
            elif not self._ready:
                ref = await self._attach(client, ref)
            if self._working_dir_pending:
                await anyio.lowlevel.checkpoint_if_cancelled()
                await self._make_working_dir(client, ref.id)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return client, ref.id

    async def _create(self, client: Client) -> WorkspaceRef:
        """Create a sandbox, record its ref before waiting for readiness, and wait until ready."""
        machine = await self._submit_create(client)
        self._ref = ref = WorkspaceRef(provider='instabox', id=machine.id)
        self._working_dir_pending = self._working_dir is not None
        logger.info('Created InstaBox machine %s (%s)', machine.id, machine.name)
        await self._wait_created(client, machine)
        self._ready = True
        return ref

    async def _submit_create(self, client: Client) -> Machine:
        """Submit `machines.create(..., wait=False)` keeping name and idempotency key across retries."""
        if self._create_name is None:
            self._create_name = f'{_NAME_PREFIX}{uuid.uuid4().hex}'
            self._create_idempotency_key = f'ik_{uuid.uuid4().hex}'
        create_call = partial(
            client.machines.create,
            self._create_name,
            template=self._template,
            snapshot_id=self._snapshot_id,
            vcpus=self._vcpus,
            mem_mib=self._mem_mib,
            persistent_disk_gib=self._persistent_disk_gib,
            metadata=self._metadata,
            org_id=self._org_id,
            auto_suspend_after_seconds=self._auto_suspend_after_seconds,
            delete_after_seconds=self._delete_after_seconds,
            gpu=self._gpu,
            wait=False,
            idempotency_key=self._create_idempotency_key,
        )
        try:
            with anyio.fail_after(_LIFECYCLE_TIMEOUT):
                return await anyio.to_thread.run_sync(create_call, abandon_on_cancel=True)
        except (instabox.WaitTimeoutError, TimeoutError) as error:
            if (found := await _find_created(client, self._create_name)) is not None:
                return found
            raise TimeoutError(
                f'InstaBox did not create the sandbox within {_LIFECYCLE_TIMEOUT:g}s; '
                'the InstaBox control plane may be unreachable.'
            ) from error
        except Exception as error:
            if isinstance(error, (instabox.APIConnectionError, instabox.ServerError, instabox.ConflictError)):
                if (found := await _find_created(client, self._create_name)) is not None:
                    return found
            translated = _translate(error, 'InstaBox refused to create the sandbox')
            if translated is error:
                raise
            # A create refusal (bad template, snapshot, or config) is unrecoverable on retry.
            raise WorkspaceUnavailableError(str(translated)) from error

    async def _wait_created(self, client: Client, machine: Machine) -> None:
        """Wait for a newly created sandbox's provisioning operation and guest readiness."""
        started = anyio.current_time()
        try:
            with anyio.fail_after(_LIFECYCLE_TIMEOUT):
                if machine.operation_id:
                    await anyio.to_thread.run_sync(
                        partial(client.operations.wait, machine.operation_id, timeout=_LIFECYCLE_TIMEOUT),
                        abandon_on_cancel=True,
                    )
                remaining = max(1.0, _LIFECYCLE_TIMEOUT - (anyio.current_time() - started))
                await anyio.to_thread.run_sync(
                    partial(client.machines.wait_ready, machine.id, timeout=remaining),
                    abandon_on_cancel=True,
                )
        except (instabox.WaitTimeoutError, TimeoutError) as error:
            raise TimeoutError(
                f'InstaBox sandbox {machine.id!r} did not become ready within {_LIFECYCLE_TIMEOUT:g}s.'
            ) from error
        except Exception as error:
            translated = _translate(error, 'InstaBox failed while starting the sandbox', machine_id=machine.id)
            if translated is error:
                raise
            raise WorkspaceUnavailableError(str(translated)) from error

    async def _attach(self, client: Client, ref: WorkspaceRef) -> WorkspaceRef:
        """Attach to an existing sandbox, starting or resuming it if it is stopped or paused."""
        machine_id = ref.id
        try:
            with anyio.fail_after(_LIFECYCLE_TIMEOUT):
                machine = await anyio.to_thread.run_sync(client.machines.get, machine_id)
                _check_machine_state(machine_id, machine)
                if not machine.running:
                    machine = await anyio.to_thread.run_sync(
                        partial(client.machines.ensure_running, machine.id, timeout=_LIFECYCLE_TIMEOUT)
                    )
                    _check_machine_state(machine.id, machine)
        except WorkspaceError:
            raise
        except (instabox.WaitTimeoutError, TimeoutError) as error:
            raise TimeoutError(
                f'InstaBox sandbox {machine_id!r} did not become ready within {_LIFECYCLE_TIMEOUT:g}s.'
            ) from error
        except Exception as error:
            translated = _translate(
                error, f'Could not attach to InstaBox sandbox {machine_id!r}', machine_id=machine_id
            )
            if translated is error:
                raise
            raise WorkspaceUnavailableError(str(translated)) from error
        if machine.id != ref.id:
            ref = WorkspaceRef(provider='instabox', id=machine.id)
            self._ref = ref
        self._ready = True
        return ref

    async def _make_working_dir(self, client: Client, machine_id: str) -> None:
        directory = self._working_dir
        assert directory is not None
        with anyio.CancelScope(shield=True):
            async with _mapped_errors(
                f'Could not create working_dir {directory!r}', client=client, machine_id=machine_id
            ):
                result = await self._exec_with_resume(
                    client,
                    machine_id,
                    ['mkdir', '-p', '--', directory],
                    env=None,
                    timeout=_REQUEST_TIMEOUT,
                )
            if result.exit_code != 0:
                raise WorkspaceError(
                    f'Could not create working_dir {directory!r} in InstaBox sandbox {machine_id}: '
                    f'{result.stderr.strip()}'
                )
            self._working_dir_pending = False

    async def aclose(self) -> None:
        """Close the `instabox.Client` this backend opened for itself.

        A client passed as `client=` is left alone, and the sandbox keeps running. A later operation
        opens a new client and attaches by `ref`. `InstaboxSandbox` calls this when the run that
        used the backend ends.
        """
        if self._client is None or not self._owns_client:
            return
        if self._operations:
            self._pending_close = True
            return

        async def close() -> None:
            async with self._lock:
                client = self._detach_client()
            if client is not None:
                await _close_quietly(client)

        await _run_shielded(close)

    def _detach_client(self) -> Client | None:
        """Forget the owned client and per-connection state; a later operation reattaches by `ref`."""
        client, self._client = self._client, None
        self._ready = False
        self._resolved_working_dir = None
        return client

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[None]:
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            should_close = self._close_after_operation or self._pending_close
            if self._operations == 0 and should_close and self._owns_client and self._client is not None:
                self._pending_close = False
                client = self._detach_client()
                assert client is not None
                await _run_shielded(lambda: _close_quietly(client))

    async def _exec_once(
        self,
        client: Client,
        machine_id: str,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None,
        timeout: int,
    ) -> ExecResult:
        call = partial(
            client.machines.exec,
            machine_id,
            argv,
            env=env or None,
            stdin='',
            timeout=timeout,
        )
        return await anyio.to_thread.run_sync(call, abandon_on_cancel=True)

    async def _exec_with_resume(
        self,
        client: Client,
        machine_id: str,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None,
        timeout: int,
        deadline: float | None = None,
    ) -> ExecResult:
        """Run `machines.exec`, resuming the sandbox once if InstaBox reports `machine_not_running`."""
        try:
            return await self._exec_once(client, machine_id, argv, env=env, timeout=timeout)
        except instabox.ConflictError as error:
            if error.code != 'machine_not_running':
                raise
            resume_timeout = (
                _LIFECYCLE_TIMEOUT
                if deadline is None
                else max(0.01, min(_LIFECYCLE_TIMEOUT, deadline - anyio.current_time()))
            )
            await anyio.to_thread.run_sync(
                partial(client.machines.ensure_running, machine_id, timeout=resume_timeout),
                abandon_on_cancel=True,
            )
            retry_timeout = timeout if deadline is None else _sdk_timeout(max(0.01, deadline - anyio.current_time()))
            return await self._exec_once(client, machine_id, argv, env=env, timeout=retry_timeout)

    async def _stop_command(self, client: Client, machine_id: str, pid_file: str) -> None:
        """Best-effort stop of a timed-out or cancelled command via its pidfile."""
        await anyio.to_thread.run_sync(
            partial(
                client.machines.exec,
                machine_id,
                ['/bin/sh', '-c', _stop_script(pid_file)],
                stdin='',
                timeout=_REQUEST_TIMEOUT,
            ),
            abandon_on_cancel=True,
        )

    async def working_dir(self) -> str:
        """Return the canonical directory commands start in, probed once per connection."""
        async with self._operation():
            if self._resolved_working_dir is None:
                result = await self.run(['pwd', '-P'], timeout=_REQUEST_TIMEOUT)
                printed = result.stdout.removesuffix('\n')
                if result.exit_code != 0 or not posixpath.isabs(printed):
                    raise WorkspaceError(
                        'Could not determine the working directory of the InstaBox sandbox: '
                        f'`pwd -P` exited {result.exit_code} and printed {result.stdout!r}.'
                    )
                self._resolved_working_dir = printed
            return self._resolved_working_dir

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run a command inside the InstaBox sandbox and return its output and exit code."""
        async with self._operation():
            check_timeout(timeout)
            argv = command_argv(command, shell)
            check_env(env)
            client, machine_id = await self._acquire()
            merged_env = {**self._env, **(env or {})}
            sdk_timeout = _sdk_timeout(timeout)
            pid_file = f'/tmp/.pydantic-ai-exec-{uuid.uuid4().hex}.pid'
            wrapped = _wrap_command(argv, cwd=self._working_dir, marker=self._missing_cwd_marker, pid_file=pid_file)
            deadline = None if timeout is None else anyio.current_time() + timeout
            async with command_deadline(
                timeout,
                stop=lambda: self._stop_command(client, machine_id, pid_file),
            ):
                async with _mapped_errors('Could not run the command', client=client, machine_id=machine_id):
                    try:
                        result = await self._exec_with_resume(
                            client, machine_id, wrapped, env=merged_env, timeout=sdk_timeout, deadline=deadline
                        )
                    except instabox.WaitTimeoutError as error:
                        raise WorkspaceTimeoutError(
                            f'Command timed out after {timeout or sdk_timeout:g} seconds'
                        ) from error
                    except instabox.APIConnectionError as error:
                        if isinstance(error.__cause__, httpx.TimeoutException):
                            raise WorkspaceTimeoutError(
                                f'Command timed out after {timeout or sdk_timeout:g} seconds'
                            ) from error
                        raise
            return self._classify_result(result, machine_id=machine_id, timeout=timeout, sdk_timeout=sdk_timeout)

    def _classify_result(
        self,
        result: ExecResult,
        *,
        machine_id: str,
        timeout: float | None,
        sdk_timeout: int,
    ) -> CommandResult:
        if result.timed_out:
            limit = timeout if timeout is not None else sdk_timeout
            raise WorkspaceTimeoutError(
                f'Command timed out after {limit:g} seconds',
                stdout=result.stdout,
                stderr=result.stderr,
            )
        if result.truncated:
            raise WorkspaceOutputLimitError(
                _OUTPUT_LIMIT_MESSAGE,
                limit=_MAX_OUTPUT_BYTES,
                stdout=result.stdout[:_OUTPUT_PREVIEW_BYTES],
                stderr=result.stderr[:_OUTPUT_PREVIEW_BYTES],
            )
        if result.exit_code == 125 and not result.stdout and result.stderr == self._missing_cwd_marker:
            raise WorkspaceError(
                f'working_dir {self._working_dir!r} does not exist in InstaBox sandbox {machine_id}. '
                'Create it there, or pass a working_dir that exists.'
            )
        return CommandResult(exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr)

    async def _call_file_op(
        self,
        client: Client,
        machine_id: str,
        call: Callable[[], _T],
        *,
        path: str,
        context: str,
    ) -> _T:
        """Run a native `client.files` call with one auto-resume on `machine_not_running` and POSIX error mapping."""
        try:
            try:
                return await anyio.to_thread.run_sync(call)
            except instabox.ConflictError as error:
                if error.code != 'machine_not_running':
                    raise
                await anyio.to_thread.run_sync(
                    partial(client.machines.ensure_running, machine_id, timeout=_LIFECYCLE_TIMEOUT)
                )
                return await anyio.to_thread.run_sync(call)
        except Exception as error:
            raise await self._translate_file_error(client, machine_id, error, path=path, context=context) from error

    async def _is_dir(self, client: Client, machine_id: str, path: str) -> bool:
        try:
            result = await self._exec_with_resume(
                client, machine_id, ['test', '-d', path], env=None, timeout=_REQUEST_TIMEOUT
            )
        except Exception:
            return False
        return result.exit_code == 0

    async def _classify_file_permission_error(
        self, client: Client, machine_id: str, error: instabox.PermissionDeniedError, path: str
    ) -> Exception:
        """Distinguish guest filesystem 403 from API-key 403 by probing the sandbox record."""
        try:
            await anyio.to_thread.run_sync(client.machines.get, machine_id)
        except (instabox.AuthenticationError, instabox.PermissionDeniedError):
            return WorkspaceUnavailableError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}')
        except instabox.NotFoundError:
            return WorkspaceUnavailableError(_gone_message(machine_id))
        except Exception:
            pass
        return PermissionError(path)

    async def _classify_not_a_file(
        self, client: Client, machine_id: str, error: instabox.ConflictError, path: str
    ) -> Exception:
        if 'not a directory' in error.message.lower():
            return NotADirectoryError(path)
        if await self._is_dir(client, machine_id, path):
            return IsADirectoryError(path)
        return OSError(f'not a regular file: {path!r}')

    async def _translate_file_error(
        self,
        client: Client,
        machine_id: str,
        error: Exception,
        *,
        path: str,
        context: str,
    ) -> Exception:
        """Translate a native `client.files` error into the matching POSIX `OSError` or `WorkspaceError`."""
        if isinstance(error, instabox.AuthenticationError):
            return WorkspaceUnavailableError(f'{safe_credential_reason(error)}. {_AUTH_MESSAGE}')
        if isinstance(error, instabox.NotFoundError):
            return (await _probe(client, machine_id)) or FileNotFoundError(path)
        if isinstance(error, instabox.PermissionDeniedError):
            return await self._classify_file_permission_error(client, machine_id, error, path)
        if isinstance(error, instabox.APIError) and error.code == 'file_too_large':
            return WorkspaceError(
                f'Could not read {path!r}: file exceeds the 10 MiB limit; inspect it with shell commands instead.'
            )
        if isinstance(error, instabox.ConflictError) and error.code == 'not_a_file':
            return await self._classify_not_a_file(client, machine_id, error, path)
        if isinstance(error, instabox.BadRequestError) and 'not a directory' in error.message.lower():
            if await self._is_dir(client, machine_id, path):
                return IsADirectoryError(path)
        translated = _translate(error, context, machine_id=machine_id)
        if not isinstance(translated, WorkspaceUnavailableError):
            if (gone := await _probe(client, machine_id)) is not None:
                return gone
        return translated

    async def read_bytes(self, path: str) -> bytes:
        async with self._operation():
            client, machine_id = await self._acquire()
            return await self._call_file_op(
                client,
                machine_id,
                partial(client.files.read_bytes, machine_id, path, max_bytes=_MAX_FILE_READ_BYTES),
                path=path,
                context=f'Could not read {path!r}',
            )

    async def write_bytes(self, path: str, data: bytes) -> None:
        async with self._operation():
            client, machine_id = await self._acquire()
            await self._call_file_op(
                client,
                machine_id,
                partial(client.files.write, machine_id, path, data, parents=True),
                path=path,
                context=f'Could not write {path!r}',
            )

    async def stat(self, path: str) -> FileEntry:
        async with self._operation():
            return await self._shell.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        async with self._operation():
            return await self._shell.list_dir(path)

    async def make_dir(self, path: str) -> None:
        async with self._operation():
            await self._shell.make_dir(path)

    async def remove(self, path: str) -> None:
        async with self._operation():
            await self._shell.remove(path)

    async def exists(self, path: str) -> bool:
        async with self._operation():
            return await self._shell.exists(path)

    async def realpath(self, path: str) -> str:
        async with self._operation():
            return await self._shell.realpath(path)
