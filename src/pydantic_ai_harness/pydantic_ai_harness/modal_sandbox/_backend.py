"""A native Modal sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK assumptions verified 2026-10-20 against Modal Python SDK 1.5.5:

* `.aio`, `from_id`, `poll`, `terminate`, and `detach` follow the native sandbox lifecycle:
  https://modal.com/docs/guide/sandboxes
* `exec` uses whole-second deadlines and has no per-command kill operation:
  https://modal.com/docs/guide/sandbox-spawn
* the native filesystem API supplies the operations used here:
  https://modal.com/docs/sdk/py/latest/Sandbox

Re-check these SDK methods before changing the protocol integration.
"""

from __future__ import annotations

import asyncio
import codecs
import importlib
import importlib.util
import logging
import math
import os
import posixpath
import sys
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

import anyio
import anyio.to_thread
from pydantic import JsonValue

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
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    absolute_path,
    check_env_types,
    check_provider,
    check_timeout,
    command_argv,
    command_deadline,
    lifecycle_span,
    new_create_name,
    require_asyncio,
    safe_credential_reason,
    stop_shielded,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DESKTOP_PACKAGES, DISPLAY, x11_display
from pydantic_ai_harness.resource_ledger import (
    ReleaseOutcome,
    ResourceEntry,
    ResourceEntryClosedError,
    ResourceKeyConflictError,
    ResourceLedger,
    ResourceLedgerError,
    ResourceOwner,
)

# Checked without importing: importing Modal reads `~/.modal.toml`, so the import itself is
# deferred to a worker thread on first use. A `None` entry in `sys.modules` blocks the import.
if sys.modules.get('modal') is None and importlib.util.find_spec('modal') is None:
    raise ImportError('Install `pydantic-ai-harness[modal]` to use ModalSandbox.')

if TYPE_CHECKING:
    import modal
    import modal.container_process
    import modal.io_streams

    from pydantic_ai.workspaces import WorkspaceCommand

__all__ = ('ModalSandboxBackend',)

DEFAULT_APP_NAME = 'pydantic-ai-harness'
# Modal's accepted range for a sandbox's lifetime, in seconds.
MIN_SANDBOX_TIMEOUT = 10
MAX_SANDBOX_TIMEOUT = 86_400
# Modal's maximum (24 hours). The framework never terminates a sandbox, so a conversation can
# continue in it for as long as Modal allows.
DEFAULT_SANDBOX_TIMEOUT = MAX_SANDBOX_TIMEOUT

_CREDENTIAL_HINT = (
    'Set MODAL_TOKEN_ID / MODAL_TOKEN_SECRET, run `modal token new`, or pass a configured `modal.Client` as `client=`.'
)

# Bound the workspace-create RPCs so a wedged control plane cannot hang acquisition.
_CREATE_TIMEOUT = 600
# Bound the name lookup that recovers a create whose reply was lost, so a stalled control
# plane still ends acquisition with the original create failure.
_RECOVER_CREATE_TIMEOUT = 30


_INTERNAL_EXEC_TIMEOUT = 10

_CLIENT_DEADLINE_EXIT = -1
_SIGKILL_EXIT = 137
# What Modal's exec reports when it cannot start the command, such as for a missing workdir.
_EXEC_FAILED_EXIT = 128

_PARTIAL_OUTPUT_LIMIT = 65_536
# Like the local backend: a runaway command (`yes`, `cat` on a huge log) must not exhaust this
# process's memory, so reading stops once combined stdout and stderr pass this.
_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
logger = logging.getLogger(__name__)


def _auth_error(error: Exception) -> WorkspaceUnavailableError:
    """Report an `AuthError` or `PermissionDeniedError`, telling missing credentials apart from rejected ones."""
    # The SDK raises `Token missing` itself, before any request, when no token is configured.
    if str(error).startswith('Token missing'):
        return WorkspaceUnavailableError(f'No Modal credentials found. {_CREDENTIAL_HINT}')
    return WorkspaceUnavailableError(
        f'{safe_credential_reason(error)}. Modal rejected the credentials. {_CREDENTIAL_HINT}'
    )


def _translate(error: Exception, *, context: str, unavailable: str, path: str | None = None) -> Exception | None:
    """Map a Modal SDK exception onto the workspace protocol's typed failures.

    Returns `None` for an exception that must propagate unchanged: Modal's connection, rate-limit,
    and internal-service errors, and anything unrecognized, are transient infrastructure failures
    that a durable engine retries. `unavailable` is the message for a sandbox that no longer
    exists; `path` is set for a filesystem operation, whose path-level errors become the builtin
    ones.
    """
    import modal

    exc = modal.exception
    if isinstance(error, (exc.AuthError, exc.PermissionDeniedError)):
        return _auth_error(error)
    # `SandboxTimeoutError` is the sandbox reaching its lifetime (`sandbox_timeout`), not a
    # command timing out; a command's own deadline is handled in `run()`.
    # For about 30 seconds after `terminate()`, Modal still polls the sandbox as running while
    # refusing exec with a `ConflictError`; only its message separates it from a transient conflict.
    if isinstance(error, (exc.NotFoundError, exc.SandboxTerminatedError, exc.SandboxTimeoutError)) or (
        isinstance(error, exc.ConflictError) and 'shutting down' in str(error).lower()
    ):
        return WorkspaceUnavailableError(unavailable)
    if path is not None:
        path_errors: tuple[tuple[type[Exception], type[OSError], str], ...] = (
            (exc.SandboxFilesystemNotFoundError, FileNotFoundError, 'No such file or directory'),
            (exc.SandboxFilesystemIsADirectoryError, IsADirectoryError, 'Is a directory'),
            (exc.SandboxFilesystemNotADirectoryError, NotADirectoryError, 'Not a directory'),
            (exc.SandboxFilesystemPermissionError, PermissionError, 'Permission denied'),
            (exc.SandboxFilesystemPathAlreadyExistsError, FileExistsError, 'File exists'),
        )
        for sdk_type, builtin, description in path_errors:
            if isinstance(error, sdk_type):
                return builtin(f'{description} in the Modal sandbox: {path!r}')
    if isinstance(
        error,
        (
            exc.InvalidError,  # `ConflictError` subclasses it; the caller probes whether the sandbox is gone
            exc.AlreadyExistsError,
            exc.ExecutionError,
            exc.RequestSizeError,
            exc.SandboxFilesystemError,
        ),
    ):
        return WorkspaceError(f'{context}: {error}')
    return None


def _unwrap_filesystem_error(error: Exception) -> Exception:
    """The SDK failure Modal's filesystem layer replaced, or `error` itself.

    Modal 1.5.5 runs each filesystem operation as an exec and re-raises what that exec raised
    `from None`: connection and service failures as a `NotFoundError` ("the Sandbox is
    unavailable"), every other SDK failure -- rate limits and internal errors included -- as a
    generic `SandboxFilesystemError`. Classifying those replacements would turn a retryable
    transport failure into a terminal one, so the original, still in `__context__`, is used.
    """
    import modal

    exc = modal.exception
    original = error.__context__
    if (
        type(error) in (exc.NotFoundError, exc.SandboxFilesystemError)
        and error.__suppress_context__
        and isinstance(original, exc.Error)
    ):
        return original
    return error


async def _file_entry(backend: ModalSandboxBackend, entry: modal.types.FileInfo, path: str) -> FileEntry:
    """The protocol entry for `entry` at `path`, with `is_dir` and `size` following a symlink.

    A dangling or looping link is reported as a file with no size.
    """
    import modal

    target: modal.types.FileInfo | None = entry
    if entry.is_symlink():
        resolved = await Workspace(backend).realpath(path)
        try:
            target = await (await backend.get_sandbox()).filesystem.stat.aio(resolved)
        except (modal.exception.SandboxFilesystemNotFoundError, modal.exception.SandboxFilesystemNotADirectoryError):
            target = None
        # `realpath` leaves a loop unresolved, so its result is still a link.
        if target is not None and target.is_symlink():
            target = None
    is_dir = target is not None and target.is_dir()
    # A directory's reported size is an implementation detail of the underlying filesystem
    # rather than a content length, so report none for it, like the built-in backends.
    size = None if target is None or is_dir else target.size
    return FileEntry(name=entry.name, path=path, is_dir=is_dir, size=size)


def _check_image(image: str | modal.Image | None) -> None:
    if image is not None and not isinstance(image, str):
        modal_sdk = importlib.import_module('modal')
        if not isinstance(image, modal_sdk.Image):
            raise TypeError('image must be a registry tag or modal.Image')


def _validate_modal_backend_args(
    *,
    sandbox: modal.Sandbox | None,
    ref: WorkspaceRef | None,
    sandbox_timeout: int,
    idle_timeout: int | None,
    allow_internet_access: bool,
    image: str | modal.Image | None,
    env: Mapping[str, str] | None,
    ledger: ResourceLedger | None,
    owner: ResourceOwner | None,
) -> None:
    if ref is not None:
        check_provider(ref, 'modal')
    if sandbox is not None and ref is not None:
        raise ValueError('pass either `sandbox` or `ref`, not both')
    if owner is not None and ledger is None:
        raise ValueError('`owner` requires `ledger` to be set')
    if ledger is not None and ref is None and sandbox is None and owner is None:
        raise ValueError('pass `owner` with `ledger` when creating a sandbox')
    if ledger is not None and sandbox is not None:
        raise ValueError('`ledger` and `owner` cannot be combined with a pre-existing `sandbox`')
    if type(sandbox_timeout) is not int or not MIN_SANDBOX_TIMEOUT <= sandbox_timeout <= MAX_SANDBOX_TIMEOUT:
        raise ValueError(
            f'sandbox_timeout must be an integer between {MIN_SANDBOX_TIMEOUT} and {MAX_SANDBOX_TIMEOUT} seconds'
        )
    if idle_timeout is not None and (type(idle_timeout) is not int or idle_timeout < 1):
        raise ValueError('idle_timeout must be a positive integer or None')
    if type(allow_internet_access) is not bool:
        raise ValueError('allow_internet_access must be a bool')
    _check_image(image)
    check_env_types(env)


# Subclassing the structural protocols makes a signature drift fail the type check on this class.
class ModalSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsDisplay):
    """A Modal sandbox implementing Pydantic AI's `WorkspaceBackend` protocol.

    Construction performs no I/O. The first operation creates or attaches to a sandbox, and the
    typed `modal.Sandbox` is available through `get_sandbox()`. The backend does not terminate the
    sandbox; terminating it is the application's job.

    Commands run in isolated process groups. Cancellation and command deadlines attempt to stop
    the foreground group without terminating the sandbox shared by other commands.

    With `desktop`, the sandbox gets a desktop on first use. The default image has the programs it needs; another
    image gets them installed then, if it can.

    Args:
        sandbox: A live `modal.Sandbox` you already have. Whoever created it owns terminating it.
        client: A `modal.Client` to create or attach with, such as one from `modal.Client.from_credentials`;
            Modal's client from the environment or config when `None`.
        ref: Identity of an existing sandbox to attach to on first use.
        image: Registry tag, or a `modal.Image`, a newly created sandbox runs. `None` (the default)
            is Debian slim with Python 3.12, `git`, and `ripgrep`.
        app_name: Modal app a newly created sandbox belongs to.
        environment_name: Optional Modal environment name for creating and looking up the app. When
            omitted with a custom `client=` and a `ledger`, raises `WorkspaceUnavailableError` if the
            server process has a `MODAL_ENVIRONMENT` configured so sandboxes are never silently created
            in the server's environment.
        create_app_if_missing: Create the Modal app when it does not exist yet.
        sandbox_timeout: Total lifetime of a newly created sandbox, in seconds (Modal's `timeout`).
            Defaults to Modal's maximum, 24 hours.
        idle_timeout: Seconds without activity after which Modal terminates a newly created
            sandbox; `None` (the default) never terminates it for being idle.
        allow_internet_access: Whether a newly created sandbox can reach the network; `False` sets Modal's
            `block_network`.
        working_dir: Absolute directory commands start in and relative paths resolve against,
            applied to every command, including in an attached sandbox. `None` (the default) is
            `/root` on the default image, otherwise the image's own working directory.
        env: Environment variables every command gets; a command's own `env` is layered on top.
        desktop: Whether the sandbox has a display for
            [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for 1280x800, or its
            `(width, height)`.
        ledger: Optional [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] to record
            created sandboxes before calling Modal and attach their sandbox ID after creation. Requires
            `owner` when creating a sandbox (`ref is None`); when resuming by `ref`, `owner` may be omitted.
        owner: [`ResourceOwner`][pydantic_ai_harness.resource_ledger.ResourceOwner] under which created
            sandboxes are recorded in `ledger`. Requires `ledger`.
    """

    def __init__(
        self,
        *,
        sandbox: modal.Sandbox | None = None,
        client: modal.Client | None = None,
        ref: WorkspaceRef | None = None,
        image: str | modal.Image | None = None,
        app_name: str = DEFAULT_APP_NAME,
        environment_name: str | None = None,
        create_app_if_missing: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        idle_timeout: int | None = None,
        allow_internet_access: bool = True,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
        ledger: ResourceLedger | None = None,
        owner: ResourceOwner | None = None,
    ) -> None:
        _validate_modal_backend_args(
            sandbox=sandbox,
            ref=ref,
            sandbox_timeout=sandbox_timeout,
            idle_timeout=idle_timeout,
            allow_internet_access=allow_internet_access,
            image=image,
            env=env,
            ledger=ledger,
            owner=owner,
        )
        self._ref = ref if sandbox is None else WorkspaceRef(provider='modal', id=sandbox.object_id)
        self._sandbox: modal.Sandbox | None = sandbox
        self._client = client
        self._image = image
        self._app_name = app_name
        self._environment_name = environment_name
        self._create_app_if_missing = create_app_if_missing
        self._sandbox_timeout = sandbox_timeout
        self._idle_timeout = idle_timeout
        self._block_network = not allow_internet_access
        self._working_dir = absolute_path('working_dir', working_dir)
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'Modal sandbox {self._ref.id if self._ref else "(not created)"}',
        )
        self._env = {**({'DISPLAY': DISPLAY} if self._display else {}), **(env or {})}
        # `_working_dir` is what was configured (`None` for the image's); the protocol needs the
        # canonical absolute path, which only `pwd -P` in the sandbox can give.
        self._resolved_working_dir: str | None = None
        self._lock = anyio.Lock()
        # Keep the detached acquisition alive after a caller's native Task.cancel().
        self._acquisition: asyncio.Task[modal.Sandbox] | None = None
        # Callers awaiting the acquisition, so a create that outlives all of them can say so.
        self._waiters = 0
        self._create_name: str | None = None
        self._ledger = ledger
        self._owner = owner
        self._ledger_pending_attach: tuple[str, str, str, str] | None = None
        self._ledger_cleanup_pending: bool = False
        self._ledger_closed: bool = False
        # The default Debian image includes setsid; custom and attached images need a probe.
        self._setsid_available: bool | None = True if image is None and ref is None and sandbox is None else None

    async def get_sandbox(self) -> modal.Sandbox:
        """Return the typed `modal.Sandbox`, for Modal features the workspace API does not cover.

        On a backend with no sandbox yet, this creates one (which Modal bills) or attaches to the one
        `ref` names, just like the first operation. Attaching by `ref` to a sandbox that no longer
        exists raises `WorkspaceUnavailableError`; it does not create a replacement. After that it
        returns the cached handle without checking that the sandbox is still running: one terminated
        elsewhere surfaces on the next operation. Calling this does not make you responsible for
        terminating the sandbox; whoever holds the `ref` decides, as before.

        Raises:
            UserError: The event loop is not asyncio.
        """
        # Every operation acquires the sandbox first, so this one check covers them all.
        require_asyncio(_ASYNCIO_ONLY)
        if self._ledger_cleanup_pending:
            await self._retry_pending_cleanup()
        if self._ledger_closed:
            raise WorkspaceUnavailableError('Modal sandbox ledger entry was closed; this workspace is unavailable.')
        if (sandbox := self._sandbox) is not None:
            if self._ledger_pending_attach is not None:
                return await self._ensure_ledger_attached()
            return sandbox
        task = self._acquisition
        if task is None or (task.done() and (task.cancelled() or task.exception() is not None)):
            # Native Task.cancel() pierces AnyIO shields. The child owns recording the ref,
            # so a cancelled caller cannot strand a committed sandbox without an identity.
            task = asyncio.create_task(self._acquire())
            self._acquisition = task
        self._waiters += 1
        try:
            return await asyncio.shield(task)
        finally:
            self._waiters -= 1

    async def _retry_pending_cleanup(self) -> None:
        """Retry termination of a sandbox whose ledger entry was closed early; refuse all work until cleaned up."""
        async with self._lock:
            if not self._ledger_cleanup_pending:
                return
            ref = self._ref
            assert ref is not None
            try:
                await terminate_sandbox(ref.id, client=self._client)
            except Exception as exc:
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {ref.id!r} was closed before attachment completed and termination still failed '
                    f'({exc}); `backend.ref` still holds its ID.'
                ) from exc
            self._ref = None
            self._ledger_cleanup_pending = False
            raise WorkspaceUnavailableError(
                f'Modal sandbox {ref.id!r} was closed before attachment completed and has now been terminated.'
            )

    async def _ensure_ledger_attached(self) -> modal.Sandbox:
        """Retry a pending ledger `attach` under `self._lock` for an already-created sandbox."""
        async with self._lock:
            if self._ledger_cleanup_pending:
                ref_id = self._ref.id if self._ref is not None else '(unknown)'
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {ref_id!r} was closed before attachment completed and awaits termination.'
                )
            if self._sandbox is not None and self._ledger_pending_attach is not None:
                await self._complete_ledger_attach(self._sandbox)
            assert self._sandbox is not None
            return self._sandbox

    async def _complete_ledger_attach(self, sandbox: modal.Sandbox) -> None:
        """Attach the confirmed sandbox ID in `self._ledger`; destroy if entry was closed early."""
        assert self._ledger is not None and self._ledger_pending_attach is not None
        name, sandbox_id, environment, app_id = self._ledger_pending_attach
        payload: dict[str, JsonValue] = {
            'app_name': self._app_name,
            'app_id': app_id,
            'name': name,
            'environment': environment,
            'sandbox_id': sandbox_id,
        }
        try:
            await self._ledger.attach(name, payload, resource_id=sandbox_id)
        except ResourceEntryClosedError as error:
            # Latch BOTH `_ledger_closed` and `_ledger_cleanup_pending` BEFORE awaiting termination so
            # even a native `Task.cancel()` (which bypasses AnyIO shields) leaves cleanup pending on retry.
            self._sandbox = None
            self._ledger_pending_attach = None
            self._ledger_closed = True
            self._ledger_cleanup_pending = True
            term_error: Exception | None = None
            with anyio.CancelScope(shield=True):
                try:
                    await terminate_sandbox(sandbox_id, client=self._client)
                except Exception as exc:
                    term_error = exc
                    logger.warning(
                        'Could not terminate Modal sandbox %s whose ledger entry %r was closed before attach',
                        sandbox_id,
                        name,
                        exc_info=True,
                    )
            if term_error is None:
                self._ref = None
                self._ledger_cleanup_pending = False
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {sandbox_id!r} ledger entry {name!r} was closed before creation attached; '
                    'the sandbox was terminated.'
                ) from error
            raise WorkspaceUnavailableError(
                f'Modal sandbox {sandbox_id!r} ledger entry {name!r} was closed before creation attached, '
                f'and automatic termination failed ({term_error}); `backend.ref` still holds its ID.'
            ) from error
        except Exception as error:
            raise ResourceLedgerError(
                f'Could not attach Modal sandbox {sandbox_id!r} to ledger entry {name!r}: {error}'
            ) from error
        self._ledger_pending_attach = None

    async def _reconcile_resumed_ledger(self, sandbox: modal.Sandbox) -> None:
        """Complete any unattached ledger entry for a sandbox resumed by `ref`.

        Pass 1 looks up `sandbox.object_id` directly by `resource_id`. Pass 2 checks unattached Modal entries
        matching this client's apps (skipping missing/unauthorized/mismatched apps, while failing closed on
        transient Modal errors or an empty-environment entry when a custom `client=` runs in a process with
        `MODAL_ENVIRONMENT` set).
        """
        if self._ledger is None:
            return
        # Pass 1: O(1) indexed lookup by provider `resource_id`, never scanning other tenants' entries.
        try:
            matched = await self._ledger.find_by_resource_id(provider='modal', resource_id=sandbox.object_id)
        except Exception as error:
            raise ResourceLedgerError(f'Could not read resource ledger entries: {error}') from error
        if matched is not None:
            if matched.releasing:
                self._ledger_closed = True
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {sandbox.object_id!r} has been claimed for release and is no longer available.'
                )
            if not matched.attached and isinstance(matched.data, dict):
                await self._attach_resumed_entry(
                    matched.key, sandbox.object_id, {**matched.data, 'sandbox_id': sandbox.object_id}
                )
            return

        # Pass 2: Check unattached Modal entries only if any exist, checking each distinct `(app_name, environment)`
        # once so missing, unauthorized, or mismatched apps are skipped without calling `Sandbox.from_name`.
        try:
            all_entries = await self._ledger.entries()
        except Exception as error:
            raise ResourceLedgerError(f'Could not read resource ledger entries: {error}') from error
        modal_entries = [e for e in all_entries if e.provider == 'modal' and isinstance(e.data, dict)]
        if await self._reconcile_resumed_by_id(sandbox, modal_entries):
            return
        await self._reconcile_resumed_by_name(sandbox, modal_entries)

    async def _reconcile_resumed_by_id(self, sandbox: modal.Sandbox, modal_entries: Sequence[ResourceEntry]) -> bool:
        """Fallback ID match for ledgers that recorded `data['sandbox_id']` without `resource_id`."""
        for entry in modal_entries:
            if not isinstance(entry.data, dict) or entry.data.get('sandbox_id') != sandbox.object_id:
                continue
            if entry.releasing:
                self._ledger_closed = True
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {sandbox.object_id!r} has been claimed for release and is no longer available.'
                )
            if not entry.attached:
                await self._attach_resumed_entry(
                    entry.key, sandbox.object_id, {**entry.data, 'sandbox_id': sandbox.object_id}
                )
            return True
        return False

    async def _lookup_app_id(self, app_name: str, environment_name: str) -> str | None:
        """Look up `(app_name, environment_name)` with `self._client`, returning its `app_id` or `None` if absent/unauthorized.

        Transient errors (connection, rate-limit, server errors) raise `ResourceLedgerError` so durable
        resume retries instead of silently skipping an entry that belongs to this sandbox.
        """
        import modal

        if not environment_name and self._client is not None:
            ambient = _current_modal_environment(modal)
            if ambient:
                raise ResourceLedgerError(
                    f'Cannot verify Modal ledger entry for app {app_name!r} with empty environment while '
                    f'process has Modal environment {ambient!r} configured.'
                )
        kwargs: dict[str, object] = {'create_if_missing': False, 'client': self._client}
        if environment_name:
            kwargs['environment_name'] = environment_name
        try:
            app = await modal.App.lookup.aio(app_name, **kwargs)  # pyright: ignore[reportArgumentType]
        except (modal.exception.NotFoundError, modal.exception.AuthError, modal.exception.PermissionDeniedError):
            return None
        except Exception as error:
            raise ResourceLedgerError(
                f'Could not look up Modal app {app_name!r} while reconciling ledger entries: {error}'
            ) from error
        raw_app_id = getattr(app, 'app_id', None)
        return raw_app_id if isinstance(raw_app_id, str) and raw_app_id else None

    async def _lookup_unattached_entry_id(self, data: dict[str, JsonValue]) -> tuple[str | None, Exception | None]:
        """Look up a Modal sandbox ID for an unattached ledger entry; returns `(object_id, error)`."""
        import modal

        app_name = data.get('app_name')
        entry_name = data.get('name')
        if not (isinstance(app_name, str) and app_name and isinstance(entry_name, str) and entry_name):
            return None, None
        env_name = data.get('environment')
        kwargs: dict[str, object] = {'client': self._client}
        if isinstance(env_name, str) and env_name:
            kwargs['environment_name'] = env_name
        try:
            found = await modal.Sandbox.from_name.aio(app_name, entry_name, **kwargs)  # pyright: ignore[reportArgumentType]
        except modal.exception.NotFoundError:
            return None, None
        except Exception as error:
            return None, error
        return found.object_id, None

    async def _entry_matches_client_app(
        self, entry: ResourceEntry, app_id_cache: dict[tuple[str, str], str | None]
    ) -> bool:
        """Return whether an unattached Modal entry belongs to an app accessible to `self._client`."""
        assert isinstance(entry.data, dict)
        app_name = entry.data.get('app_name')
        if not (isinstance(app_name, str) and app_name):
            return False
        entry_app_id = entry.data.get('app_id')
        if isinstance(entry_app_id, str) and entry_app_id:
            raw_env = entry.data.get('environment')
            env_name = raw_env if isinstance(raw_env, str) else ''
            cache_key = (app_name, env_name)
            if cache_key not in app_id_cache:
                app_id_cache[cache_key] = await self._lookup_app_id(app_name, env_name)
            return app_id_cache[cache_key] == entry_app_id
        return True

    async def _matching_unattached_entries(self, modal_entries: Sequence[ResourceEntry]) -> list[ResourceEntry]:
        """Keep only unattached entries whose `(app_name, environment)` resolves to the entry's `app_id` on `self._client`.

        Verifying each distinct `(app_name, environment)` once per resume skips missing, unauthorized, or
        mismatched apps without calling `Sandbox.from_name` (while propagating transient lookup errors via
        `ResourceLedgerError`) and still reconciles sandboxes created under an earlier `app_name` in the same
        Modal account.
        """
        unattached = [e for e in modal_entries if not e.attached and isinstance(e.data, dict)]
        if not unattached:
            return []
        app_id_cache: dict[tuple[str, str], str | None] = {}
        candidates = [entry for entry in unattached if await self._entry_matches_client_app(entry, app_id_cache)]
        return sorted(
            candidates,
            key=lambda e: 0 if isinstance(e.data, dict) and e.data.get('app_name') == self._app_name else 1,
        )

    async def _reconcile_resumed_by_name(self, sandbox: modal.Sandbox, modal_entries: Sequence[ResourceEntry]) -> None:
        """Pass 2: check unattached Modal entries matching this client's `app_id`, isolating unrelated tenants."""
        ordered = await self._matching_unattached_entries(modal_entries)
        lookup_error: Exception | None = None
        for entry in ordered:
            assert isinstance(entry.data, dict)
            found_id, err = await self._lookup_unattached_entry_id(entry.data)
            if err is not None:
                lookup_error = lookup_error or err
                continue
            if found_id != sandbox.object_id:
                continue
            if entry.releasing:
                self._ledger_closed = True
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {sandbox.object_id!r} has been claimed for release and is no longer available.'
                )
            await self._attach_resumed_entry(
                entry.key, sandbox.object_id, {**entry.data, 'sandbox_id': sandbox.object_id}
            )
            return
        if lookup_error is not None:
            raise ResourceLedgerError(
                f'Could not verify unattached Modal ledger entries while resuming {sandbox.object_id!r}: {lookup_error}'
            ) from lookup_error

    async def _attach_resumed_entry(self, key: str, sandbox_id: str, data: dict[str, JsonValue]) -> None:
        assert self._ledger is not None
        try:
            await self._ledger.attach(key, data, resource_id=sandbox_id)
        except ResourceEntryClosedError as error:
            self._ledger_closed = True
            raise WorkspaceUnavailableError(f'Modal sandbox {sandbox_id!r} ledger entry {key!r} was closed.') from error
        except Exception as error:
            raise ResourceLedgerError(
                f'Could not attach resumed Modal sandbox {sandbox_id!r} to ledger entry {key!r}: {error}'
            ) from error

    async def _acquire(self) -> modal.Sandbox:
        async with self._lock:
            if self._ledger_cleanup_pending:
                # Re-checked outside `_lock` in `get_sandbox`, or if two callers raced.
                ref_id = self._ref.id if self._ref is not None else '(unknown)'
                raise WorkspaceUnavailableError(
                    f'Modal sandbox {ref_id!r} was closed before attachment completed and awaits termination.'
                )
            if self._ledger_closed:
                raise WorkspaceUnavailableError('Modal sandbox ledger entry was closed; this workspace is unavailable.')
            if (sandbox := self._sandbox) is not None:
                if self._ledger_pending_attach is not None:
                    await self._complete_ledger_attach(sandbox)
                return sandbox
            ref = self._ref
            with lifecycle_span(self, 'modal', attach=ref is not None):
                await _import_modal()
                if ref is not None:
                    sandbox = await self._attach(ref.id)
                    await self._reconcile_resumed_ledger(sandbox)
                    self._sandbox = sandbox
                    self._ref = WorkspaceRef(provider='modal', id=sandbox.object_id)
                else:
                    sandbox, environment, app_id = await self._create()
                    # Record `_sandbox` and `_ref` before any further `await` so a caller cancelled
                    # during `ledger.attach` still sees the ref and never strands a billing sandbox.
                    self._sandbox = sandbox
                    self._ref = WorkspaceRef(provider='modal', id=sandbox.object_id)
                    if self._ledger is not None:
                        assert self._create_name is not None
                        self._ledger_pending_attach = (self._create_name, sandbox.object_id, environment, app_id)
                    # Logged at creation, so the ID survives whatever later ends the run.
                    logger.info('Created Modal sandbox %s', sandbox.object_id)
                    if not self._waiters:
                        # Every caller was cancelled while Modal created it, so no `finally` or error hook
                        # saw a ref to terminate; this log is the only record of a sandbox that bills. A
                        # caller still counted here resumes only after the ref above is recorded, as nothing
                        # in between awaits, so its own cleanup finds it.
                        logger.warning(
                            'Created Modal sandbox %s after every caller waiting for it was cancelled; it keeps '
                            'running until its `sandbox_timeout` ends it unless you terminate it with '
                            "`ModalSandbox().destroy(WorkspaceRef(provider='modal', id=...))`",
                            sandbox.object_id,
                        )
                    if self._ledger_pending_attach is not None:
                        await self._complete_ledger_attach(sandbox)
            return sandbox

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._ref

    @property
    def display(self) -> Display | None:
        """The sandbox's desktop, when created with `desktop=True`."""
        return self._display

    @asynccontextmanager
    async def _mapped_errors(
        self, sandbox: modal.Sandbox, context: str, path: str | None = None
    ) -> AsyncGenerator[None]:
        """Raise the protocol's typed failure for a Modal exception, and let anything else through."""
        try:
            yield
        except Exception as wrapped:
            error = _unwrap_filesystem_error(wrapped) if path is not None else wrapped
            mapped = await _failure(sandbox, error, context, path)
            if mapped is None:
                raise error
            raise mapped from error

    async def read_bytes(self, path: str) -> bytes:
        absolute_path('path', path)
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not read {path!r}', path):
            # Modal's filesystem read opens a FIFO in blocking mode and can stream a device without
            # end, and its FileInfo omits the file kind. Like the local backend, refuse anything but
            # a regular file before that unbounded SDK read; a missing path or a directory falls
            # through to the SDK's own error. `test` follows links, as the read does. Only a clean
            # pass reaches the read, so a probe Modal killed at its deadline fails closed.
            probe = await sandbox.exec.aio(
                'sh',
                '-c',
                'test -f "$1" || test -d "$1" || ! test -e "$1"',
                'modal-probe',
                path,
                timeout=_INTERNAL_EXEC_TIMEOUT,
                workdir='/',
                text=False,
            )
            if (code := await probe.wait.aio()) == 1:
                raise OSError(f'Not a regular file in the Modal sandbox: {path!r}')
            if code != 0:
                # A check killed because the sandbox died is the sandbox's failure, not this path's.
                raise await _probe(sandbox, exec_probe=True) or WorkspaceError(
                    f'Could not check what {path!r} is in the Modal sandbox: the check exited {code}.'
                )
            return await sandbox.filesystem.read_bytes.aio(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        absolute_path('path', path)
        # Modal takes the data first, creates missing parents, and replaces existing contents.
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not write {path!r}', path):
            # Modal replaces a leaf link; resolve it in the sandbox before writing.
            target = await Workspace(self).realpath(path)
            # `realpath` leaves a loop unresolved; writing there would replace the link.
            if (await self.run(['test', '-L', target], timeout=_INTERNAL_EXEC_TIMEOUT)).exit_code == 0:
                raise OSError(f'Symlink loop in the Modal sandbox: {path!r}')
            await sandbox.filesystem.write_bytes.aio(data, target)

    async def stat(self, path: str) -> FileEntry:
        absolute_path('path', path)
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not stat {path!r}', path):
            info = await sandbox.filesystem.stat.aio(path)
            entry = await _file_entry(self, info, path)
            # Listings retain broken links, but stat follows them like the local backend.
            if info.is_symlink() and entry.size is None and not entry.is_dir:
                raise FileNotFoundError(path)
            return entry

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        absolute_path('path', path)
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not list {path!r}', path):
            entries = await sandbox.filesystem.list_files.aio(path)
            # Limit simultaneous SDK requests without making large link-heavy listings serial.
            limit = anyio.Semaphore(8)
            results: list[FileEntry | None] = [None] * len(entries)
            errors: list[Exception] = []

            async def resolve(index: int, entry: modal.types.FileInfo) -> None:
                async with limit:
                    try:
                        results[index] = await _file_entry(self, entry, posixpath.join(path, entry.name))
                    except Exception as error:
                        # Raised below, outside the task group, so error mapping sees the SDK
                        # error rather than an ExceptionGroup.
                        errors.append(error)
                        group.cancel_scope.cancel()

            async with anyio.create_task_group() as group:
                for index, entry in enumerate(entries):
                    group.start_soon(resolve, index, entry)
            if errors:
                raise errors[0]
            return [result for result in results if result is not None]

    async def make_dir(self, path: str) -> None:
        absolute_path('path', path)
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not create directory {path!r}', path):
            await sandbox.filesystem.make_directory.aio(path)

    async def remove(self, path: str) -> None:
        absolute_path('path', path)
        sandbox = await self.get_sandbox()
        async with self._mapped_errors(sandbox, f'Could not remove {path!r}', path):
            # The removal is recursive, so refuse the working directory and its ancestors, like the
            # built-in backends. The leaf stays unresolved: removing a link removes only the link.
            root = await self.working_dir()
            parent = await Workspace(self).realpath(posixpath.dirname(path))
            target = posixpath.normpath(posixpath.join(parent, posixpath.basename(path)))
            if root == target or root.startswith(target.rstrip('/') + '/'):
                raise ValueError('cannot remove the workspace root or its ancestor')
            await sandbox.filesystem.remove.aio(path, recursive=True)

    async def exists(self, path: str) -> bool:
        try:
            await self.stat(path)
        except (FileNotFoundError, NotADirectoryError):
            # Modal splits "there is nothing at that path" in two: a missing entry, and a
            # non-leaf component that is a file.
            return False
        return True

    async def _open_ledger_entry(self, name: str, app_id: str, environment: str) -> None:
        if self._ledger is None:
            return
        assert self._owner is not None
        if not app_id:
            raise WorkspaceUnavailableError(
                f'Modal app {self._app_name!r} returned no `app_id`; cannot safely track sandbox in `ResourceLedger`.'
            )
        open_data: dict[str, JsonValue] = {
            'app_name': self._app_name,
            'app_id': app_id,
            'name': name,
            'environment': environment,
        }
        try:
            await self._ledger.open(name, provider='modal', owner=self._owner, data=open_data)
        except ResourceKeyConflictError:
            raise
        except ResourceEntryClosedError as error:
            # Terminal: the entry was claimed for release (e.g. owner deleted), so durable retries must stop.
            self._ledger_closed = True
            raise WorkspaceUnavailableError(
                f'Modal sandbox ledger entry {name!r} was claimed for release; creation cancelled.'
            ) from error
        except Exception as error:
            raise ResourceLedgerError(f'Could not open resource ledger entry {name!r}: {error}') from error

    async def _lookup_app(self) -> tuple[modal.App, str]:
        """Resolve the Modal app before opening the ledger entry so we record its globally unique `app_id`."""
        import modal

        app: modal.App | None = None
        lookup_kwargs: dict[str, object] = {
            'create_if_missing': self._create_app_if_missing,
            'client': self._client,
        }
        if self._environment_name:
            lookup_kwargs['environment_name'] = self._environment_name
        try:
            with anyio.move_on_after(_CREATE_TIMEOUT):
                app = await modal.App.lookup.aio(self._app_name, **lookup_kwargs)  # pyright: ignore[reportArgumentType]
        except Exception as error:
            if (failure := _create_failure(error)) is None:
                raise
            raise failure from error
        if app is None:
            raise TimeoutError(f'Modal app lookup for {self._app_name!r} did not complete within {_CREATE_TIMEOUT}s.')
        raw_app_id = getattr(app, 'app_id', None)
        return app, raw_app_id if isinstance(raw_app_id, str) else ''

    def _build_image(self) -> modal.Image:
        import modal

        if self._image is None:
            return modal.Image.debian_slim(python_version='3.12').apt_install(
                'git', 'ripgrep', *(DESKTOP_PACKAGES if self._display else ())
            )
        if isinstance(self._image, str):
            return modal.Image.from_registry(self._image)  # pyright: ignore[reportUnknownMemberType]
        return self._image

    async def _create(self) -> tuple[modal.Sandbox, str, str]:
        """Provision a fresh Modal sandbox and return `(sandbox, environment_name, app_id)`."""
        import modal

        sandbox: modal.Sandbox | None = None
        create_attempted = False
        if self._create_name is None:
            self._create_name = new_create_name()
        name = self._create_name
        environment = _resolve_modal_environment(
            modal,
            environment_name=self._environment_name,
            client=self._client,
            has_ledger=self._ledger is not None,
        )
        app, app_id = await self._lookup_app()
        await self._open_ledger_entry(name, app_id, environment)
        try:
            # Shielded so that a caller cancelled mid-create still gets the sandbox Modal made:
            # `get_sandbox` records it before the cancellation is delivered, so `ref` names it and
            # a retry reuses it. Only the local deadline interrupts the call; a sandbox created
            # after it fires is reaped at its `sandbox_timeout`.
            with anyio.CancelScope(shield=True), anyio.move_on_after(_CREATE_TIMEOUT):
                built = self._build_image()
                variables: dict[str, str | None] | None = dict(self._env) if self._env else None
                create_attempted = True
                sandbox = await modal.Sandbox.create.aio(  # pyright: ignore[reportUnknownMemberType]
                    app=app,
                    image=built,
                    name=name,
                    # The default image has no WORKDIR (`/`); start in its user's home, as a login shell would.
                    workdir=self._working_dir or ('/root' if self._image is None else None),
                    env=variables,
                    timeout=self._sandbox_timeout,
                    idle_timeout=self._idle_timeout,
                    block_network=self._block_network,
                    client=self._client,
                )
        except Exception as error:
            if create_attempted and (recovered := await self._recover_create(name)) is not None:
                return recovered, environment, app_id
            if (failure := _create_failure(error)) is None:
                raise
            raise failure from error
        if sandbox is None:
            if create_attempted and (recovered := await self._recover_create(name)) is not None:
                return recovered, environment, app_id
            # Keep the name across retries, so a late commit can still be recovered.
            raise TimeoutError(
                f'Modal sandbox creation did not complete within {_CREATE_TIMEOUT}s; '
                'an image build or pull may still be running. Check for an existing sandbox before retrying.'
            )
        return sandbox, environment, app_id

    async def _recover_create(self, name: str) -> modal.Sandbox | None:
        """Reattach a sandbox whose create RPC committed but whose response was lost."""
        import modal

        try:
            with anyio.move_on_after(_RECOVER_CREATE_TIMEOUT):
                kwargs: dict[str, object] = {'client': self._client}
                if self._environment_name:
                    kwargs['environment_name'] = self._environment_name
                sandbox = await modal.Sandbox.from_name.aio(self._app_name, name, **kwargs)  # pyright: ignore[reportArgumentType]
                return sandbox if await sandbox.poll.aio() is None else None
            return None
        except modal.exception.NotFoundError:
            return None
        except Exception:
            # Recovery is best effort; retain the original failure for retry policy.
            logger.warning('Could not check whether named Modal sandbox creation completed', exc_info=True)
            return None

    async def _attach(self, sandbox_id: str) -> modal.Sandbox:
        """Attach to a Modal sandbox that already exists.

        Modal hands back a handle for a sandbox it still knows about even after that sandbox
        has terminated, so this polls: a `WorkspaceRef` must not resolve to a dead environment.
        Nothing is recreated in its place -- a run that expected files there must be told they
        are gone, not handed an empty sandbox.
        """
        import modal

        try:
            sandbox = await modal.Sandbox.from_id.aio(sandbox_id, client=self._client)
            finished = await sandbox.poll.aio()
        except Exception as error:
            mapped = _translate(
                error,
                context=f'Could not connect to Modal sandbox {sandbox_id!r}',
                unavailable=_unavailable_message(sandbox_id),
            )
            if mapped is None:
                raise
            # A malformed stored ref cannot become valid by retrying an attach.
            if isinstance(error, modal.exception.InvalidError):
                raise WorkspaceUnavailableError(_unavailable_message(sandbox_id)) from error
            raise mapped from error
        if finished is not None:
            raise WorkspaceUnavailableError(_unavailable_message(sandbox_id))
        return sandbox

    async def working_dir(self) -> str:
        """The sandbox's working directory (absolute POSIX path)."""
        # Modal exposes no API for a running sandbox's working directory -- it is the image's,
        # or the configured `working_dir` every command is given -- so ask the sandbox itself,
        # which also canonicalizes a configured path. It cannot change, so the probe is an
        # idempotent read: overlapping first calls may each run their own `pwd`, get the same
        # answer, and the cache converges. No lock needed.
        if self._resolved_working_dir is None:
            sandbox = await self.get_sandbox()
            result = await self.run(['pwd', '-P'], timeout=_INTERNAL_EXEC_TIMEOUT)
            printed = result.stdout.removesuffix('\n')
            # Caching anything but an absolute path would make every later `resolve()` mis-resolve relative paths.
            if result.exit_code != 0 or not posixpath.isabs(printed):
                raise WorkspaceError(
                    f'Could not determine the working directory of Modal sandbox {sandbox.object_id!r}: '
                    f'`pwd` exited {result.exit_code} and printed {result.stdout!r}.'
                )
            self._resolved_working_dir = printed
        return self._resolved_working_dir

    async def _has_setsid(self, sandbox: modal.Sandbox) -> bool:
        # Idempotent, like `working_dir()`: concurrent first runs may each probe.
        if self._setsid_available is None:
            async with self._mapped_errors(sandbox, 'Could not check Modal process isolation'):
                probe = await sandbox.exec.aio(
                    'sh',
                    '-c',
                    'command -v setsid >/dev/null 2>&1 && setsid -w true',
                    timeout=_INTERNAL_EXEC_TIMEOUT,
                    workdir='/',
                    text=False,
                )
                self._setsid_available = await probe.wait.aio() == 0
        return self._setsid_available

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Execute a command and wait for it to complete.

        A shell command runs as `/bin/sh -c <command>`. Cancellation and command deadlines
        stop its foreground process group, without terminating the shared sandbox.
        """
        check_timeout(timeout)
        # Modal executes argv and never a shell string, so shell interpretation is requested
        # explicitly through `/bin/sh -c`, the one shell every sandbox image carries.
        argv = command_argv(command, shell)
        if self._display is not None:
            # Started after the command is checked, so a bad one doesn't create a sandbox, and before it runs, so a
            # program the command opens shows on the screen.
            await self._display.start()
        return await self._run_argv(argv, env=env or {}, timeout=timeout, shell=shell)

    async def _run_argv(
        self, argv: list[str], *, env: Mapping[str, str], timeout: float | None, shell: bool = False
    ) -> CommandResult:
        """Run `argv` without starting the display, as the display's own commands do."""
        if not shell:
            # Through `sh`, so a program that can't start exits 127 or 126 as it does in `sh`.
            argv = ['/bin/sh', '-c', 'exec "$@"', 'sh', *argv]
        # Given per command, not only at creation, so an attached sandbox honors it too.
        workdir = self._working_dir
        variables: dict[str, str | None] | None = {**self._env, **env} or None
        # Acquiring the sandbox and probing for setsid have their own bounds; the timeout is the command's alone.
        sandbox = await self.get_sandbox()
        # Without setsid, only the wrapper leader can be signalled, not its descendants.
        isolated = await self._has_setsid(sandbox)
        started_at = time.monotonic()
        # Modal takes whole seconds and reads 0 as no deadline, so round up. The client
        # deadline below includes exec-start, collection, and stream drain.
        deadline = None if timeout is None else max(1, math.ceil(timeout))
        timed_out = '' if timeout is None else f'Command timed out after {timeout:g} seconds'
        token = uuid4().hex
        pid_file = f'/tmp/.pydantic-modal-{token}.pid'
        cancel_file = f'/tmp/.pydantic-modal-{token}.cancel'
        # Register a killable group before running user code; a tombstone prevents a late
        # exec-start reply from launching work after its caller has been cancelled.
        # `setsid -w` waits for its child; without -w Modal reports success after the fork.
        # Keep the group leader alive while the child runs, so it can remove its marker
        # after completion. A cancelled late start still sees the tombstone before user code,
        # and removes it: no other start can follow for this token.
        start_script = (
            'test ! -e "$1" || { rm -f "$1"; exit 143; }; pid_file=$2; echo $$ > "$pid_file"; '
            'if test -e "$1"; then rm -f "$pid_file" "$1"; exit 143; fi; '
            'shift 2; "$@" </dev/null; status=$?; rm -f "$pid_file"; exit "$status"'
        )
        wrapped = [
            *(['setsid', '-w'] if isolated else []),
            'sh',
            '-c',
            start_script,
            'modal-command',
            cancel_file,
            pid_file,
            *argv,
        ]
        stop_script = _stop_script(isolated)

        stop_errors: list[Exception] = []
        stop = partial(_stop_command, sandbox, stop_script, cancel_file, pid_file, stop_errors)

        snapshots = ['', '']

        def captured() -> tuple[str, str]:
            return snapshots[0], snapshots[1]

        exit_event = anyio.Event()
        done_event = anyio.Event()
        results: list[tuple[str, str, int, float]] = []
        errors: list[Exception] = []
        async with command_deadline(timeout, stop=stop, output=captured):
            async with self._mapped_errors(sandbox, 'Command could not run in the workspace'):
                process = await sandbox.exec.aio(*wrapped, timeout=deadline, workdir=workdir, env=variables, text=False)
        command_error: WorkspaceTimeoutError | None = None
        async with anyio.create_task_group() as group:

            async def collect() -> None:
                try:
                    results.append(await _collect_output(process, snapshots, exit_event))
                except Exception as error:
                    errors.append(error)
                    exit_event.set()
                finally:
                    done_event.set()

            group.start_soon(collect)
            try:
                async with command_deadline(
                    _remaining(timeout, started_at, at_least=0.001), stop=stop, output=captured
                ):
                    await exit_event.wait()
            except WorkspaceTimeoutError as error:
                # This deadline is what remains of the command's; report the one the caller gave.
                command_error = WorkspaceTimeoutError(timed_out, stdout=error.stdout, stderr=error.stderr)
                group.cancel_scope.cancel()
            else:
                # Once the process exits, output gets a short grace past its command deadline to drain.
                with anyio.move_on_after(_remaining(timeout, started_at, at_least=2)) as drain_scope:
                    await done_event.wait()
                if drain_scope.cancelled_caught:
                    group.cancel_scope.cancel()
                    stdout, stderr = captured()
                    command_error = WorkspaceTimeoutError(timed_out, stdout=stdout, stderr=stderr)
        if command_error is not None:
            # Modal keeps a terminated sandbox's commands running through its ~30s shutdown
            # grace, so the deadline can fire first; a stop refused then shows the sandbox is gone.
            unavailable = _unavailable_message(sandbox.object_id)
            if stop_errors and isinstance(
                gone := _translate(stop_errors[0], context='', unavailable=unavailable), WorkspaceUnavailableError
            ):
                raise gone from command_error
            raise command_error
        if errors:
            # The process may still be running when its output or exit status cannot be read,
            # or when it passed the output limit.
            await stop_shielded(stop)
            if (
                not isinstance(errors[0], WorkspaceOutputLimitError)
                and (mapped := await _failure(sandbox, errors[0], 'Could not read the command result')) is not None
            ):
                raise mapped from errors[0]
            raise errors[0]
        return await self._classify_exit(
            sandbox, results[0], started_at=started_at, deadline=deadline, timed_out=timed_out, workdir=workdir
        )

    async def _classify_exit(
        self,
        sandbox: modal.Sandbox,
        result: tuple[str, str, int, float],
        *,
        started_at: float,
        deadline: int | None,
        timed_out: str,
        workdir: str | None,
    ) -> CommandResult:
        stdout, stderr, exit_code, exited_at = result

        timed_out_by_modal = deadline is not None and (
            exit_code == _CLIENT_DEADLINE_EXIT or (exit_code == _SIGKILL_EXIT and exited_at - started_at >= deadline)
        )
        if timed_out_by_modal:
            # A sandbox destroyed near the command deadline can produce the same exit as a command
            # timeout. Probe before classifying it so the workspace's terminal state wins.
            if (gone := await _probe(sandbox, exec_probe=True)) is not None:
                raise gone
            raise WorkspaceTimeoutError(timed_out, stdout=stdout, stderr=stderr)
        if exit_code == _SIGKILL_EXIT:
            # 137 can also be a user's SIGKILL; only a sandbox that is gone proves the workspace
            # died. Modal kills a terminated sandbox's commands with 137 at the end of its shutdown
            # grace while it still polls as running, so the probe also tries an exec.
            # Keep a stalled control-plane probe from delaying an otherwise valid command result.
            with anyio.move_on_after(2):
                if (gone := await _probe(sandbox, exec_probe=True)) is not None:
                    raise gone
        if exit_code == _EXEC_FAILED_EXIT and workdir is not None and not await self._dir_exists(sandbox, workdir):
            # Modal reports a missing workdir as a 128 exit with its own error text, before the
            # command starts: typically an attached sandbox, since a created one gets it made.
            raise WorkspaceError(
                f'working_dir {workdir!r} does not exist in Modal sandbox {sandbox.object_id!r}. '
                'Create it there, or pass a working_dir that exists.'
            )
        return CommandResult(exit_code=exit_code, stdout=stdout, stderr=stderr)

    async def _dir_exists(self, sandbox: modal.Sandbox, path: str) -> bool:
        async with self._mapped_errors(sandbox, 'Could not check the working directory'):
            probe = await sandbox.exec.aio('test', '-d', path, timeout=_INTERNAL_EXEC_TIMEOUT, workdir='/', text=False)
            return await probe.wait.aio() == 0


async def _collect_output(
    process: modal.container_process.ContainerProcess[bytes], snapshots: list[str], exit_event: anyio.Event
) -> tuple[str, str, int, float]:
    """Drain both streams and wait as one owned operation."""
    pieces: tuple[list[str], list[str]] = ([], [])
    received = 0

    async def read(reader: modal.io_streams.StreamReader[bytes], index: int) -> str:
        nonlocal received
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        async for chunk in reader:
            text = decoder.decode(chunk)
            pieces[index].append(text)
            # Keep a bounded snapshot even when Modal interrupts a streaming read.
            snapshots[index] = (snapshots[index] + text)[-_PARTIAL_OUTPUT_LIMIT:]
            received += len(chunk)
            if received > _MAX_OUTPUT_BYTES:
                raise WorkspaceOutputLimitError(
                    "Modal command output exceeded the 10 MiB limit; redirect the command's output to a "
                    'file and read part of it instead',
                    limit=_MAX_OUTPUT_BYTES,
                    stdout=''.join(pieces[0])[:_PARTIAL_OUTPUT_LIMIT],
                    stderr=''.join(pieces[1])[:_PARTIAL_OUTPUT_LIMIT],
                )
        tail = decoder.decode(b'', final=True)
        pieces[index].append(tail)
        snapshots[index] = (snapshots[index] + tail)[-_PARTIAL_OUTPUT_LIMIT:]
        return ''.join(pieces[index])

    stdout, stderr, exit_code = '', '', 0
    exited_at = math.inf
    read_error: Exception | None = None

    async with anyio.create_task_group() as group:

        async def collect(reader: modal.io_streams.StreamReader[bytes], index: int) -> None:
            nonlocal stdout, stderr, read_error
            try:
                result = await read(reader, index)
                if index == 0:
                    stdout = result
                else:
                    stderr = result
            except Exception as error:
                # Cancel the other reader and wait together; preserve the SDK error
                # without wrapping a single failure in an ExceptionGroup.
                read_error = error
                group.cancel_scope.cancel()

        async def wait() -> None:
            nonlocal exit_code, exited_at, read_error
            try:
                exit_code = await process.wait.aio()
                # Output can drain later; classify a deadline kill by the process exit time.
                exited_at = time.monotonic()
                exit_event.set()
            except Exception as error:
                read_error = error
                group.cancel_scope.cancel()

        group.start_soon(collect, process.stdout, 0)
        group.start_soon(collect, process.stderr, 1)
        group.start_soon(wait)
    if read_error is not None:
        raise read_error

    return stdout, stderr, exit_code, exited_at


def _remaining(timeout: float | None, started_at: float, *, at_least: float) -> float | None:
    """What is left of `timeout` since `started_at`, and at least `at_least`; `None` without a timeout."""
    return None if timeout is None else max(at_least, timeout - (time.monotonic() - started_at))


def _stop_script(isolated: bool) -> str:
    # dash's builtin kill rejects `--`; the negative PID addresses the group. Give TERM
    # a short grace period, then KILL survivors (including TERM-ignoring descendants).
    # A pid marker proves the start already happened, so the tombstone is no longer needed.
    target = '-"$pid"' if isolated else '"$pid"'
    return (
        'touch "$1"; if test -f "$2"; then '
        f'pid=$(cat "$2"); kill -TERM {target} 2>/dev/null || true; '
        f'i=0; while kill -0 {target} 2>/dev/null && test "$i" -lt 5; do '
        'sleep 0.2; i=$((i+1)); done; '
        f'if kill -0 {target} 2>/dev/null; then kill -KILL {target} 2>/dev/null || true; fi; '
        'rm -f "$1"; fi; rm -f "$2"'
    )


async def _stop_command(
    sandbox: modal.Sandbox, stop_script: str, cancel_file: str, pid_file: str, errors: list[Exception]
) -> None:
    try:
        stopper = await sandbox.exec.aio(
            'sh',
            '-c',
            stop_script,
            'modal-stop',
            cancel_file,
            pid_file,
            timeout=2,
            # The working directory may have been deleted by the command itself.
            workdir='/',
            text=False,
        )
        await _check_stop(stopper, sandbox.object_id)
    except Exception as error:
        # Stop can fail when the sandbox is already gone; preserve the original
        # cancellation/error and leave its ref available for explicit cleanup.
        errors.append(error)
        logger.warning('Could not stop Modal command in sandbox %s', sandbox.object_id, exc_info=True)


async def _check_stop(process: modal.container_process.ContainerProcess[bytes], sandbox_id: str) -> None:
    if await process.wait.aio() != 0:
        logger.warning('Modal command stop exited nonzero in sandbox %s', sandbox_id)


async def _import_modal() -> None:
    # Importing Modal reads `~/.modal.toml`. The import binds nothing to this loop:
    # Modal runs its clients on its own event-loop thread.
    await anyio.to_thread.run_sync(importlib.import_module, 'modal')


_ASYNCIO_ONLY = 'Modal needs the asyncio event loop: the Modal SDK runs its calls on asyncio tasks.'


def _resolve_modal_environment(
    modal_sdk: object, *, environment_name: str | None, client: object | None, has_ledger: bool
) -> str:
    """Resolve the Modal environment to use and record, refusing implicit server-environment leaks when a ledger is set.

    Modal's SDK reads the process's `MODAL_ENVIRONMENT` (or `~/.modal.toml`) whenever `environment_name` is
    omitted or `''`, even when a custom `client=` is supplied. When a `ResourceLedger` is configured, raising
    prevents silently provisioning a tenant's sandbox in the server's environment or recording a mismatched
    environment in the ledger; without a ledger, existing `client=` callers keep their prior behavior.
    """
    ambient = _current_modal_environment(modal_sdk)
    if not has_ledger:
        return environment_name or ambient
    if environment_name is not None:
        if environment_name == '' and client is not None and ambient:
            raise WorkspaceUnavailableError(
                f'Cannot leave `environment_name` empty with a custom Modal `client=` while the process '
                f'has Modal environment {ambient!r} configured; pass `environment_name=` explicitly.'
            )
        return environment_name or ambient
    if client is not None and ambient:
        raise WorkspaceUnavailableError(
            f'Cannot omit `environment_name` with a custom Modal `client=` while the process has Modal '
            f'environment {ambient!r} configured; pass `environment_name=` explicitly so the sandbox is not '
            "created in the server's environment."
        )
    return ambient


def _current_modal_environment(modal_sdk: object) -> str:
    """Active Modal environment name from Modal's config or `MODAL_ENVIRONMENT`, or `''` for workspace default."""
    config_mod = getattr(modal_sdk, 'config', None)
    config = getattr(config_mod, 'config', None)
    if config is not None:
        getter = getattr(config, 'get', None)
        value = getter('environment') if callable(getter) else None
        if isinstance(value, str) and value:
            return value
    return os.environ.get('MODAL_ENVIRONMENT') or ''


async def verify_modal_app(
    app_name: str,
    expected_app_id: str,
    *,
    environment_name: str = '',
    client: modal.Client | None = None,
) -> None:
    """Verify `client` resolves `(app_name, environment_name)` to the exact `expected_app_id`.

    A Modal `app_id` uniquely identifies `(workspace, environment, app_name)` across token rotations
    and dedicated sweeper tokens. Any mismatch (wrong Modal account, wrong environment, or missing
    app) raises `WorkspaceError` so a misconfigured sweeper never treats a lookup miss as deleted.
    """
    require_asyncio(_ASYNCIO_ONLY)
    await _import_modal()
    import modal

    try:
        kwargs: dict[str, object] = {'create_if_missing': False, 'client': client}
        if environment_name:
            kwargs['environment_name'] = environment_name
        app = await modal.App.lookup.aio(app_name, **kwargs)  # pyright: ignore[reportArgumentType]
    except modal.exception.NotFoundError as error:
        raise WorkspaceError(
            f'Modal app {app_name!r} (expected {expected_app_id!r}) was not found for this client/environment; '
            'refusing to treat its sandboxes as missing.'
        ) from error
    except (modal.exception.AuthError, modal.exception.PermissionDeniedError) as error:
        raise _auth_error(error) from error

    actual_app_id = getattr(app, 'app_id', None)
    if actual_app_id != expected_app_id:
        raise WorkspaceError(
            f'Modal app {app_name!r} resolved to {actual_app_id!r}, expected {expected_app_id!r} '
            '(wrong Modal account or environment).'
        )


async def terminate_sandbox(
    sandbox_id: str,
    *,
    check_running: bool = False,
    client: modal.Client | None = None,
) -> ReleaseOutcome:
    """Terminate a sandbox by ID without attaching; one that no longer exists returns `'not_found'`."""
    require_asyncio(_ASYNCIO_ONLY)
    await _import_modal()
    import modal

    try:
        # A dead sandbox cannot be opened for work, but its ID still identifies the resource to terminate.
        sandbox = await modal.Sandbox.from_id.aio(sandbox_id, client=client)
        finished = await sandbox.poll.aio() if check_running else None
        await sandbox.terminate.aio()
        return 'not_found' if finished is not None else 'released'
    except modal.exception.NotFoundError:
        return 'not_found'
    except (modal.exception.AuthError, modal.exception.PermissionDeniedError) as error:
        raise _auth_error(error) from error
    except modal.exception.InvalidError as error:
        # Modal answers a malformed ID with a plain `InvalidError`, not `NotFoundError`; its
        # subclasses (such as `ConflictError`) mean something else and propagate unchanged.
        if type(error) is not modal.exception.InvalidError:
            raise
        raise WorkspaceUnavailableError(
            f'Modal does not recognize {sandbox_id!r} as a sandbox ID, so there is no sandbox to terminate. '
            'Pass the ref of a sandbox this provider created or attached to.'
        ) from error


async def terminate_named_sandbox(
    app_name: str,
    name: str,
    *,
    environment_name: str | None = None,
    client: modal.Client | None = None,
) -> ReleaseOutcome:
    """Terminate a sandbox by app name and sandbox name; one that does not exist returns `'not_found'`."""
    require_asyncio(_ASYNCIO_ONLY)
    await _import_modal()
    import modal

    try:
        kwargs: dict[str, object] = {'client': client}
        if environment_name:
            kwargs['environment_name'] = environment_name
        sandbox = await modal.Sandbox.from_name.aio(app_name, name, **kwargs)  # pyright: ignore[reportArgumentType]
        finished = await sandbox.poll.aio()
        await sandbox.terminate.aio()
        return 'not_found' if finished is not None else 'released'
    except modal.exception.NotFoundError:
        return 'not_found'
    except (modal.exception.AuthError, modal.exception.PermissionDeniedError) as error:
        raise _auth_error(error) from error
    except modal.exception.InvalidError as error:
        if type(error) is not modal.exception.InvalidError:
            raise
        raise WorkspaceUnavailableError(
            f'Modal rejected sandbox lookup for {name!r} in app {app_name!r}: {error}'
        ) from error


def _unavailable_message(sandbox_id: str) -> str:
    return (
        f'The Modal sandbox {sandbox_id!r} is no longer running: it was terminated, or it reached its '
        "`sandbox_timeout` or `idle_timeout`. Pass `workspace='new'` to start a fresh sandbox."
    )


async def _failure(sandbox: modal.Sandbox, error: Exception, context: str, path: str | None = None) -> Exception | None:
    """Translate an SDK failure on `sandbox`, or `None` to let it propagate.

    Two Modal errors do not say whether the sandbox is gone: exec on a dead sandbox raises
    `ConflictError`, which Modal also uses for transient aborts, and the filesystem layer reports a
    dead sandbox as a generic `SandboxFilesystemError`. For those, the sandbox is probed before the
    error is reported as an ordinary operation failure.
    """
    import modal

    mapped = _translate(error, context=context, unavailable=_unavailable_message(sandbox.object_id), path=path)
    if type(mapped) is WorkspaceError and isinstance(
        error, (modal.exception.ConflictError, modal.exception.SandboxFilesystemError)
    ):
        return await _probe(sandbox, exec_probe=isinstance(error, modal.exception.SandboxFilesystemError)) or mapped
    return mapped


def _create_failure(error: Exception) -> WorkspaceUnavailableError | None:
    """Translate a failed sandbox create, or `None` to let it propagate."""
    import modal

    if isinstance(error, modal.exception.AlreadyExistsError):
        # A durable `ensure` names its sandbox from its create token, which every attempt shares, so an
        # earlier attempt holds the name, and the lookup that would reattach to it failed or timed out.
        # Left unmapped, so a durable engine retries instead of ending the run.
        return None
    message = f'Could not start Modal sandbox: {error}'
    mapped = _translate(error, context=message, unavailable=message)
    # SDK releases disagree on whether image build errors live in modal.exception.
    if type(error).__name__ == 'ImageBuildError':
        return WorkspaceUnavailableError(message)
    if mapped is None:
        return None
    # Modal refused the request itself: an unknown app or image, or an invalid argument
    # such as a `sandbox_timeout` above its limit. Retrying cannot fix that, so it ends
    # the run rather than going back to the model.
    return mapped if isinstance(mapped, WorkspaceUnavailableError) else WorkspaceUnavailableError(message)


async def _probe(sandbox: modal.Sandbox, *, exec_probe: bool) -> WorkspaceUnavailableError | None:
    """`WorkspaceUnavailableError` if `sandbox` has stopped running, else `None`.

    With `exec_probe`, a sandbox that polls as running is also asked to start an exec.
    """
    # Probing only after an error keeps the extra round trip off successful operations.
    unavailable = _unavailable_message(sandbox.object_id)
    try:
        finished = await sandbox.poll.aio()
        if finished is None and exec_probe:
            # A terminated sandbox that is still shutting down polls as running, fails filesystem
            # calls with a generic error, and kills its commands with 137; only exec names the state.
            with anyio.fail_after(_INTERNAL_EXEC_TIMEOUT):
                await sandbox.exec.aio('true', timeout=_INTERNAL_EXEC_TIMEOUT)
    except Exception as probe_error:
        # A probe failing for any other reason, a transport error included, leaves the
        # original error standing rather than replacing it.
        mapped = _translate(probe_error, context='', unavailable=unavailable)
        return mapped if isinstance(mapped, WorkspaceUnavailableError) else None
    if finished is not None:
        return WorkspaceUnavailableError(unavailable)
    return None
