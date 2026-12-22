"""Azure Container Apps sandbox lifecycle, client ownership, readiness, and HTTP error mapping."""

from __future__ import annotations

import logging
import os
import posixpath
import shlex
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from enum import Enum
from typing import TYPE_CHECKING, Literal, TypeVar

import anyio
import anyio.lowlevel

from pydantic_ai.durable_exec._workspace import workspace_create_token
from pydantic_ai.workspaces import (
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    lifecycle_span,
    new_create_name,
    require_asyncio,
    run_to_completion,
    running_on_asyncio,
    safe_credential_reason,
)

if TYPE_CHECKING:
    from azure.containerapps.sandbox.models import ExecResult

try:
    from azure.containerapps.sandbox import endpoint_for_region
    from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient
    from azure.core.exceptions import (
        ClientAuthenticationError,
        HttpResponseError,
        ResourceNotFoundError,
        ServiceRequestError as ServiceRequestError,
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

ENV_SUBSCRIPTION_ID = 'AZURE_SUBSCRIPTION_ID'
ENV_RESOURCE_GROUP = 'AZURE_RESOURCE_GROUP'
ENV_SANDBOX_GROUP = 'AZURE_CONTAINERAPPS_SANDBOX_GROUP'
ENV_REGION = 'AZURE_CONTAINERAPPS_SANDBOX_REGION'
ENV_ENDPOINT = 'AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT'

_ROLE = 'Container Apps SandboxGroup Data Owner'
_ASYNCIO_ONLY = 'AzureContainerAppsSandbox needs the asyncio event loop: the Azure SDK runs every request on asyncio.'

# Bounds the create POST (and any label reconciliation) with SDK retries disabled.
_CREATE_TIMEOUT = 120
# Bounds waiting for a sandbox to reach Running (after create or on resume).
_LIFECYCLE_TIMEOUT = 300
_STATE_POLL_INTERVAL = 1.0
# Per-attempt read timeout for short backend `exec` and file calls.
REQUEST_TIMEOUT = 60
TEARDOWN_TIMEOUT = 10

_TRANSITIONAL_STATES = frozenset({'creating', 'starting', 'stopping'})
_RESUMABLE_STATES = frozenset({'stopped', 'suspended', 'idle'})
_TERMINAL_STATES = frozenset({'deleting', 'failed'})


class NotRunningError(Exception):
    """Internal signal that Azure refused a request with HTTP 409 because the sandbox is not running."""


class _Missing(Exception):
    """Internal signal that the file API returned 404 on a running sandbox."""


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


def auth_error(error: ClientAuthenticationError) -> WorkspaceUnavailableError:
    return WorkspaceUnavailableError(
        f'{safe_credential_reason(error)}. Azure rejected the credentials, or they lack the {_ROLE!r} role on the '
        'sandbox group.'
    )


def gone_message(sandbox_id: str) -> str:
    return (
        f'The Azure Container Apps sandbox {sandbox_id!r} no longer exists, or cannot be resumed. '
        "Pass `workspace='new'` to start a fresh sandbox."
    )


_PATH_ERRORS: tuple[tuple[str, type[OSError]], ...] = (
    ('file exists', FileExistsError),
    ('already exists', FileExistsError),
    ('permission denied', PermissionError),
    ('not a directory', NotADirectoryError),
    ('is a directory', IsADirectoryError),
    ('too many levels of symbolic links', OSError),
)


def path_error(message: str, path: str) -> OSError | None:
    """Map an Azure file API diagnostic tail onto a builtin `OSError`, ignoring text inside the path itself."""
    tail = message.rsplit(': ', 1)[-1].lower()
    for marker, builtin in _PATH_ERRORS:
        if marker in tail:
            return builtin(f'{message.strip()} (in the Azure Container Apps sandbox: {path!r})')
    return None


def _error_detail_text(error: HttpResponseError) -> str:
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


def is_not_running_error(error: HttpResponseError) -> bool:
    if error.status_code != 409:
        return False
    lowered = _error_detail_text(error).lower()
    return any(marker in lowered for marker in ('not running', 'suspended', 'stopped', 'idle'))


def is_transient_error(error: BaseException) -> bool:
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
    """A `SandboxGroupClient` opened from the environment, with the credential it closes alongside it."""

    def __init__(self, client: SandboxGroupClient, credential: DefaultAzureCredential) -> None:
        self.client = client
        self.credential = credential

    @classmethod
    async def open(cls) -> _OwnedClient:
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
            with anyio.move_on_after(TEARDOWN_TIMEOUT, shield=True):
                await credential.close()
            raise
        return cls(client, credential)

    async def close(self) -> None:
        """Close the client and its credential, each with its own bounded shielded timeout."""
        for name, close in (('client', self.client.close), ('credential', self.credential.close)):
            with anyio.move_on_after(TEARDOWN_TIMEOUT, shield=True) as deadline:
                try:
                    await close()
                except Exception as error:
                    logger.warning('Could not close the Azure Container Apps sandbox %s: %r', name, error)
            if deadline.cancelled_caught:
                logger.warning(
                    'Closing the Azure Container Apps sandbox %s did not complete within %ss.', name, TEARDOWN_TIMEOUT
                )


async def destroy_sandbox(client: SandboxGroupClient | None, sandbox_id: str) -> None:
    """Delete a sandbox without resuming it; one that is already gone returns quietly."""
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
        raise auth_error(error) from error
    finally:
        if owned is not None:
            await owned.close()


class SandboxSession:
    """Owns the Azure sandbox's client, readiness, canonical working directory, and HTTP error mapping."""

    def __init__(
        self,
        backend: WorkspaceBackend,
        *,
        client: SandboxGroupClient | None,
        ref: WorkspaceRef | None,
        disk: str | None,
        disk_id: str | None,
        snapshot_id: str | None,
        cpu: str,
        memory: str,
        auto_suspend_seconds: int,
        auto_suspend_mode: AutoSuspendMode,
        working_dir: str | None,
    ) -> None:
        self._backend = backend
        self.client = client
        self._owned: _OwnedClient | None = None
        self.ref = ref
        self._disk = disk
        self._disk_id = disk_id
        self._snapshot_id = snapshot_id
        self._cpu = cpu
        self._memory = memory
        self._auto_suspend_seconds = auto_suspend_seconds
        self._auto_suspend_mode: AutoSuspendMode = auto_suspend_mode
        self._configured_working_dir = working_dir
        self._sandbox: SandboxClient | None = None
        self._create_name: str | None = None
        self._create_ambiguous = False
        self._ready = False
        self._last_used: float | None = None
        self._resolved_working_dir: str | None = None
        self._working_dir_pending = False
        self._lock = anyio.Lock()
        # Persistent policy while no run owns the backend (unclaimed `_SuppliedBackend`): close after each op.
        self.close_after_operation = False
        # One-shot deferred close set by an overlapping `aclose()` while operations are in flight.
        self._deferred_close = False
        self._operations = 0

    def mark_used(self) -> None:
        self._last_used = time.monotonic()

    async def aclose(self) -> None:
        """Close the client this session opened; caller-supplied clients are left alone."""
        if self.client is not None or not running_on_asyncio():
            return
        if self._operations:
            # Record deferred close even if `_owned` is still being opened by the in-flight operation.
            self._deferred_close = True
            return
        if self._owned is None:
            return
        owned = self._detach_client()
        assert owned is not None
        await run_to_completion(owned.close)

    def _detach_client(self) -> _OwnedClient | None:
        owned, self._owned = self._owned, None
        self._sandbox = None
        self._ready = False
        self._last_used = None
        self._resolved_working_dir = None
        self._deferred_close = False
        return owned

    @asynccontextmanager
    async def operation(self) -> AsyncGenerator[None]:
        self._operations += 1
        try:
            yield
        finally:
            self._operations -= 1
            should_close = self.close_after_operation or self._deferred_close
            if self._operations == 0 and should_close:
                self._deferred_close = False
                if self._owned is not None:
                    owned = self._detach_client()
                    assert owned is not None
                    await run_to_completion(owned.close)

    async def acquire(self) -> SandboxClient:
        """Return a running `SandboxClient`, creating, attaching, or resuming as needed."""
        require_asyncio(_ASYNCIO_ONLY)
        async with self._lock:
            if not self._ready:
                with lifecycle_span(self._backend, PROVIDER, attach=self.ref is not None):
                    sandbox = await self._start_sandbox()
            else:
                sandbox = self._sandbox
                ref = self.ref
                assert sandbox is not None and ref is not None
                if self._last_used is None or time.monotonic() - self._last_used >= self._auto_suspend_seconds:
                    await self._wait_until_running(sandbox, ref.id)
                    self._last_used = time.monotonic()
                await self._ensure_working_dir(sandbox)
        await anyio.lowlevel.checkpoint_if_cancelled()
        return sandbox

    async def _start_sandbox(self) -> SandboxClient:
        group = self.client
        if group is None:
            if self._owned is None:
                self._owned = await _OwnedClient.open()
            group = self._owned.client
        if (ref := self.ref) is None:
            ref = await run_to_completion(lambda: self._create(group))
        sandbox = self._sandbox
        if sandbox is None:
            sandbox = self._sandbox = group.get_sandbox_client(ref.id)
        await self._wait_until_running(sandbox, ref.id)
        self._ready = True
        self._last_used = time.monotonic()
        await self._ensure_working_dir(sandbox)
        return sandbox

    async def run_with_resume(self, fn: Callable[[SandboxClient], Awaitable[_T]]) -> _T:
        """Run `fn` against a running sandbox, resuming and retrying once if Azure reports HTTP 409 not-running."""
        sandbox = await self.acquire()
        try:
            result = await fn(sandbox)
        except NotRunningError:
            async with self._lock:
                self._last_used = None
            sandbox = await self.acquire()
            try:
                result = await fn(sandbox)
            except NotRunningError as error:
                raise WorkspaceError(
                    f'The Azure Container Apps sandbox {sandbox.sandbox_id!r} is not running.'
                ) from error
        self._last_used = time.monotonic()
        return result

    async def resume(self) -> SandboxClient:
        """Force a readiness check/resume and return the running sandbox."""
        async with self._lock:
            self._last_used = None
        return await self.acquire()

    async def working_dir(self) -> str:
        """Return the canonical physical working directory (`pwd -P`), resolved once per attachment."""
        if self._resolved_working_dir is None:

            async def resolve(sandbox: SandboxClient) -> str:
                return await self._resolve_working_dir(sandbox)

            self._resolved_working_dir = await self.run_with_resume(resolve)
        return self._resolved_working_dir

    async def _ensure_working_dir(self, sandbox: SandboxClient) -> None:
        if not self._working_dir_pending:
            return
        await anyio.lowlevel.checkpoint_if_cancelled()
        directory = self._configured_working_dir
        assert directory is not None
        # Create and resolve the canonical path in one short command; retry once if Azure reports 409.
        cmd = f'mkdir -p -- {shlex.quote(directory)} && cd -- {shlex.quote(directory)} && pwd -P'
        try:
            result = await run_to_completion(lambda: self.exec(sandbox, cmd))
        except NotRunningError as error:
            assert self.ref is not None
            await self._wait_until_running(sandbox, self.ref.id)
            try:
                result = await run_to_completion(lambda: self.exec(sandbox, cmd))
            except NotRunningError:
                raise WorkspaceError(
                    f'The Azure Container Apps sandbox {sandbox.sandbox_id!r} is not running.'
                ) from error
        printed = result.stdout.removesuffix('\n')
        if result.exit_code != 0 or not posixpath.isabs(printed):
            raise WorkspaceError(
                f'Could not create working_dir {directory!r} in Azure Container Apps sandbox '
                f'{sandbox.sandbox_id}: {result.stderr.strip() or result.stdout!r}'
            )
        self._resolved_working_dir = printed
        self._working_dir_pending = False

    async def _resolve_working_dir(self, sandbox: SandboxClient) -> str:
        if self._configured_working_dir is None:
            cmd = 'pwd -P'
        else:
            cmd = f'cd -- {shlex.quote(self._configured_working_dir)} && pwd -P'
        result = await self.exec(sandbox, cmd)
        printed = result.stdout.removesuffix('\n')
        if result.exit_code != 0 or not posixpath.isabs(printed):
            raise WorkspaceError(
                f'Could not determine the working directory of Azure Container Apps sandbox '
                f'{sandbox.sandbox_id}: {result.stderr.strip() or f"`pwd -P` exited {result.exit_code} ({result.stdout!r})"}'
            )
        return printed

    async def _find_created_sandbox(self, group: SandboxGroupClient, create_name: str) -> SandboxClient | None:
        """Look up a non-terminal sandbox created with `create_name`; failures propagate instead of duplicating."""
        try:
            async for existing in group.list_sandboxes(
                labels={'pydantic-ai-create': create_name}, retry_total=0, read_timeout=REQUEST_TIMEOUT
            ):
                raw_state = existing.state.value if isinstance(existing.state, Enum) else existing.state
                if existing.id and (raw_state or '').lower() not in _TERMINAL_STATES:
                    return group.get_sandbox_client(existing.id)
        except ClientAuthenticationError as error:
            raise auth_error(error) from error
        return None

    async def _create(self, group: SandboxGroupClient) -> WorkspaceRef:
        sandbox: SandboxClient | None = None
        with anyio.fail_after(_CREATE_TIMEOUT):
            if self._snapshot_id is None:
                reconcile = self._create_ambiguous or workspace_create_token() is not None
                self._create_name = self._create_name or new_create_name()
                if reconcile:
                    sandbox = await self._find_created_sandbox(group, self._create_name)
            if sandbox is None:
                sandbox = await self._post_create(group)
        self._create_ambiguous = False
        self.ref = ref = WorkspaceRef(provider=PROVIDER, id=sandbox.sandbox_id)
        self._sandbox = sandbox
        self._working_dir_pending = self._configured_working_dir is not None
        logger.info('Created Azure Container Apps sandbox %s', sandbox.sandbox_id)
        return ref

    async def _post_create(self, group: SandboxGroupClient) -> SandboxClient:
        kwargs: dict[str, object] = {
            'disk': self._disk,
            'disk_id': self._disk_id,
            'snapshot_id': self._snapshot_id,
            'retry_total': 0,
            'read_timeout': _CREATE_TIMEOUT,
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
        # Mark ambiguous before the POST so an outer `fail_after` cancellation still triggers label reconciliation.
        self._create_ambiguous = True
        try:
            return await group.create_sandbox(**kwargs)  # pyright: ignore[reportArgumentType]
        except ClientAuthenticationError as error:
            self._create_ambiguous = False
            raise auth_error(error) from error
        except HttpResponseError as error:
            status = error.status_code
            if status is None or status == 429 or not 400 <= status < 500:
                raise
            self._create_ambiguous = False
            raise WorkspaceUnavailableError(
                f'Could not create an Azure Container Apps sandbox: {error.message}'
            ) from error

    async def _poll_state(self, sandbox: SandboxClient, sandbox_id: str, remaining: float) -> tuple[str, object]:
        try:
            info = await sandbox.get(retry_total=0, read_timeout=min(REQUEST_TIMEOUT, remaining))
        except ResourceNotFoundError as error:
            raise WorkspaceUnavailableError(gone_message(sandbox_id)) from error
        except ClientAuthenticationError as error:
            raise auth_error(error) from error
        raw_state = info.state.value if isinstance(info.state, Enum) else info.state
        return (raw_state or '').lower(), raw_state

    async def _resume_sandbox(self, sandbox: SandboxClient, sandbox_id: str, remaining: float) -> bool:
        try:
            await sandbox.ensure_running(timeout=max(1, int(remaining)))
            return True
        except ResourceNotFoundError as error:
            raise WorkspaceUnavailableError(gone_message(sandbox_id)) from error
        except ClientAuthenticationError as error:
            raise auth_error(error) from error
        except RuntimeError as error:
            if any(f"'{state}'" in str(error).lower() for state in _TRANSITIONAL_STATES):
                return False
            raise WorkspaceUnavailableError(f'{gone_message(sandbox_id)} Azure reported: {error}') from error

    async def _wait_until_running(self, sandbox: SandboxClient, sandbox_id: str) -> None:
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
                raise WorkspaceUnavailableError(f'{gone_message(sandbox_id)} Azure reported state {raw_state!r}.')
            if state in _RESUMABLE_STATES and await self._resume_sandbox(sandbox, sandbox_id, remaining):
                return
            if state not in _TRANSITIONAL_STATES and state not in _RESUMABLE_STATES:
                raise WorkspaceUnavailableError(
                    f'{gone_message(sandbox_id)} Azure reported unexpected state {raw_state!r}.'
                )
            await anyio.sleep(min(_STATE_POLL_INTERVAL, max(0.0, deadline - time.monotonic())))

    async def exec(self, sandbox: SandboxClient, line: str, *, read_timeout: float = REQUEST_TIMEOUT) -> ExecResult:
        """Run one short command with HTTP errors mapped to the workspace protocol."""
        async with self.mapped_errors(sandbox, None):
            return await sandbox.exec(line, read_timeout=read_timeout, retry_total=0)

    async def call_file(self, sandbox: SandboxClient, path: str, call: Callable[[], Awaitable[_T]]) -> _T:
        """Run one file API call on `path`, mapping HTTP errors onto workspace / OSError types."""
        try:
            async with self.mapped_errors(sandbox, path):
                return await call()
        except _Missing:
            raise _not_found(path) from None

    @asynccontextmanager
    async def mapped_errors(self, sandbox: SandboxClient, path: str | None) -> AsyncGenerator[None]:
        try:
            yield
        except ClientAuthenticationError as error:
            raise auth_error(error) from error
        except ResourceNotFoundError as error:
            if path is None or not await self._sandbox_exists(sandbox):
                raise WorkspaceUnavailableError(gone_message(sandbox.sandbox_id)) from error
            raise _Missing from error
        except HttpResponseError as error:
            status = error.status_code
            if status is None or status == 429 or not 400 <= status < 500:
                raise
            if is_not_running_error(error):
                raise NotRunningError from error
            message = error.message or str(error)
            if path is not None and (builtin := path_error(message, path)) is not None:
                raise builtin from error
            raise WorkspaceError(f'The Azure Container Apps sandbox refused the request: {message}') from error

    async def _sandbox_exists(self, sandbox: SandboxClient) -> bool:
        try:
            await sandbox.get(retry_total=0, read_timeout=REQUEST_TIMEOUT)
        except ResourceNotFoundError:
            return False
        except ClientAuthenticationError as error:
            raise auth_error(error) from error
        return True
