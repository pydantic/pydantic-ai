"""A Render sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

External assumptions verified against the stable Sandbox API of Render SDK 1.6.0 and
https://render.com/docs/sandboxes: asynchronous exec streams keep running after the
client disconnects, `copy_to`/`copy_from` transfer file contents, and the default image
provides Python 3 on Linux. Recheck them with the live suite when upgrading the SDK.
"""

from __future__ import annotations

import asyncio
import json
import logging
import posixpath
import shlex
import shutil
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from functools import partial
from importlib.resources import files
from tempfile import gettempdir
from uuid import uuid4

import anyio
import anyio.to_thread

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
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
    check_integer,
    check_provider,
    check_timeout,
    command_argv,
    lifecycle_span,
    require_asyncio,
    run_to_completion,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DISPLAY, x11_display

try:
    from render import RenderAsync
    from render.client.errors import ClientError, RateLimitError
    from render.sandbox import SandboxDownloadError, SandboxFileNotFoundError, SandboxNotFoundError
except ImportError as _import_error:  # pragma: no cover - exercised by the clean-import test
    raise ImportError('Install `pydantic-ai-harness[render]` to use RenderSandbox.') from _import_error

from ._commands import client_scope, close_client, open_client, prepare_command, run_command

logger = logging.getLogger(__name__)

# The most Render allows, as for `ModalSandbox`, so a long run is not cut off with its files.
DEFAULT_SANDBOX_TIMEOUT = 86_400
_READINESS_TIMEOUT = 60.0
_OPERATION_TIMEOUT = 30.0
# Render allows 100 API requests a minute; readiness polling stays well under that.
_POLL_INTERVAL = 1.0
# Transfers get the base timeout plus this much per byte, as E2B's uploads do, so large files can finish.
_MIN_BYTES_PER_SECOND = 256 * 1024
_HELPER = files('pydantic_ai_harness.render_sandbox').joinpath('_file_transfer.py').read_text()


def check_sandbox_timeout(value: int) -> None:
    """Raise `UserError` unless `value` is a lifetime Render accepts."""
    check_integer('sandbox_timeout', value)
    if value > 86_400:
        raise UserError(f'sandbox_timeout must be at most 86400 seconds, got {value!r}.')


_ASYNCIO_ONLY = 'Render sandbox needs the asyncio event loop: the backend runs its calls on asyncio tasks.'


class RenderSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsDisplay):
    """A [Render sandbox](https://render.com/docs/sandboxes) as a Pydantic AI [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend].

    Building one does no I/O. Built without a ref, the first operation creates a sandbox; built with one,
    it attaches and never creates a replacement. The backend never terminates the sandbox: whoever holds
    the ref does, with `RenderSandbox.destroy(ref)`.

    Commands and file operations use the same sandbox. On timeout or cancellation, stopping a command
    and its children is best effort. An unconfirmed stop is logged, and the sandbox remains usable.

    Args:
        client: An optional caller-owned `render.RenderAsync`, never closed here. When `None`, credentials
            come from `RENDER_API_KEY` and `RENDER_WORKSPACE_ID`, and the backend opens its own client, closed
            when its last operation in flight ends. `RenderSandbox` keeps it open until the run ends.
        ref: Identity of an existing sandbox to attach to on first use.
        allow_internet_access: Whether a newly created sandbox may reach the internet.
        sandbox_timeout: Seconds a newly created sandbox lives before Render terminates it, 1 to 86400.
        working_dir: Absolute directory commands start in and relative paths resolve against. Created on a
            new sandbox; an attached sandbox must already have it. `None` uses the sandbox's home directory.
        env: Environment variables every command gets; per-command `env` is layered on top. Nothing is
            read from the host environment.
        desktop: Whether the sandbox has a display for
            [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]: `True` for 1280x800, or its
            `(width, height)`. The first use installs the programs it needs with `apt-get`, so a new sandbox needs
            `allow_internet_access`.
    """

    def __init__(
        self,
        *,
        client: RenderAsync | None = None,
        ref: WorkspaceRef | None = None,
        allow_internet_access: bool = True,
        sandbox_timeout: int = DEFAULT_SANDBOX_TIMEOUT,
        working_dir: str | None = None,
        env: Mapping[str, str] | None = None,
        desktop: bool | tuple[int, int] = False,
    ) -> None:
        if ref is not None:
            check_provider(ref, 'render')
        check_sandbox_timeout(sandbox_timeout)
        check_env(env)
        self._client = client
        self._ref = ref
        # The client this backend opened for itself, when `client` is `None`.
        self._own_client: RenderAsync | None = None
        self._client_lock = anyio.Lock()
        self._operations = 0
        # Cleared while a run keeps the client open. Otherwise it closes when the last operation ends, so a
        # backend dropped by a durable task or another event loop leaves no pool behind.
        self._close_after_operation = True
        self._allow_internet_access = allow_internet_access
        self._sandbox_timeout = sandbox_timeout
        absolute_path('working_dir', working_dir)
        self._working_dir = working_dir
        # Metadata operations use core's shell implementation over this backend's commands, as Sprites does.
        self._shell = _ShellFilesystem(self)
        self._lock = anyio.Lock()
        self._resolved_working_dir: str | None = None
        # A sandbox this backend created still needs its `working_dir` made, even if readiness is retried.
        self._working_dir_pending = False
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'Render sandbox {self._ref.id if self._ref else "(not created)"}',
        )
        # An existing sandbox already has whatever its display needs.
        if self._display and ref is None and not allow_internet_access:
            raise UserError(
                "A new desktop sandbox installs the display's programs with `apt-get` on first use, which needs "
                '`allow_internet_access=True`.'
            )
        self._env = {**({'DISPLAY': DISPLAY} if self._display else {}), **(env or {})}

    @property
    def display(self) -> Display | None:
        """The sandbox's desktop, when created with `desktop=True`."""
        return self._display

    @property
    def ref(self) -> WorkspaceRef | None:
        """The sandbox's identity: `None` until a fresh one is created, then set for good."""
        return self._ref

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[RenderAsync]:
        require_asyncio(_ASYNCIO_ONLY)
        if self._client is not None:
            yield self._client
            return
        self._operations += 1
        try:
            async with self._client_lock:  # concurrent first operations share one client
                if self._own_client is None:
                    # The SDK's constructor reads package metadata from disk for its User-Agent.
                    self._own_client = await anyio.to_thread.run_sync(open_client)
                client = self._own_client
            yield client
        finally:
            self._operations -= 1
            await self._close_if_idle()

    async def _close_if_idle(self) -> None:
        client = self._own_client
        if self._operations == 0 and self._close_after_operation and client is not None:
            # Detached before any await, so an operation starting meanwhile opens its own client.
            self._own_client = None
            await run_to_completion(lambda: close_client(client))

    async def _create(self, client: RenderAsync) -> None:
        try:
            async with asyncio.timeout(_OPERATION_TIMEOUT):  # noqa: TID251  (not converted to anyio yet)
                sandbox = await client.sandboxes.create(
                    timeout_seconds=self._sandbox_timeout,
                    # Render suspends idle sandboxes by default, and a suspended one never reports `running`.
                    idle_timeout_seconds=0,
                    network_policy='allow-all' if self._allow_internet_access else 'deny-all',
                )
        except RateLimitError:
            raise
        except ClientError as error:
            # Render's own reason, such as an account without a payment card, is what the user can act on. An
            # error with a cause failed before Render answered, and its message can quote the request's API key.
            reason = '' if error.__cause__ is not None else f': {error}'
            raise WorkspaceUnavailableError(f'Could not create a Render sandbox{reason}') from error
        self._ref = WorkspaceRef(provider='render', id=sandbox.id)
        self._working_dir_pending = True
        logger.info('Created Render sandbox %s', sandbox.id)

    async def _ensure_ready(self, client: RenderAsync) -> str:
        async with self._lock:
            if self._resolved_working_dir is not None:
                return self._resolved_working_dir
            with lifecycle_span(self, 'render', attach=self._ref is not None):
                if self._ref is None:
                    # Record the paid sandbox's ref even if this caller is cancelled meanwhile.
                    await run_to_completion(lambda: self._create(client))
                assert self._ref is not None
                try:
                    async with asyncio.timeout(_READINESS_TIMEOUT):  # noqa: TID251  (not converted to anyio yet)
                        while True:
                            sandbox = await client.sandboxes.from_id(self._ref.id)
                            if sandbox.status == 'running':
                                break
                            if sandbox.status in ('errored', 'terminated'):
                                raise WorkspaceUnavailableError(f'Render sandbox is {sandbox.status}')
                            await asyncio.sleep(_POLL_INTERVAL)  # noqa: TID251  (not converted to anyio yet)
                    resolve = prepare_command(
                        command_argv(self._resolve_script(), shell=True), working_dir='/', env=self._env
                    )
                    result = await run_command(
                        client, self._ref.id, resolve, timeout=_OPERATION_TIMEOUT, stop_client=self._client
                    )
                except RateLimitError:
                    raise
                except ClientError as error:
                    raise WorkspaceUnavailableError('Render sandbox is missing or access was rejected') from error
                except TimeoutError as error:
                    raise TimeoutError('Render sandbox readiness exceeded its deadline') from error
                resolved = self._canonical_dir(result)
            self._resolved_working_dir = resolved
            self._working_dir_pending = False
            return self._resolved_working_dir

    def _resolve_script(self) -> str:
        """Shell that prints the canonical working directory, making a configured one on a new sandbox."""
        if self._working_dir is None:
            return 'cd && pwd -P'
        path = shlex.quote(self._working_dir)
        prepare = f'mkdir -p -- {path} && ' if self._working_dir_pending else ''
        return f'{prepare}cd -- {path} && pwd -P'

    def _canonical_dir(self, result: CommandResult) -> str:
        """The directory `_resolve_script` printed, or `WorkspaceUnavailableError` if it printed none."""
        cwd = result.stdout.rstrip('\n')
        if result.exit_code != 0 or not cwd.startswith('/') or '\n' in cwd:
            wanted = 'the home directory' if self._working_dir is None else f'working_dir {self._working_dir!r}'
            raise WorkspaceUnavailableError(f'{wanted} is unavailable in the sandbox')
        return posixpath.normpath(cwd)

    async def working_dir(self) -> str:
        async with self._operation() as client:
            return await self._ensure_ready(client)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run once with stdin at EOF, attempting to stop the command on timeout or cancellation."""
        argv = command_argv(command, shell)
        check_timeout(timeout)
        check_env(env)
        values = {**self._env, **(env or {})}
        # Checked against the configured directory first, so a command too large to send creates no sandbox.
        prepare_command(
            argv, working_dir=self._resolved_working_dir or self._working_dir or '/', env=values, timeout=timeout
        )
        if self._display is not None:
            # Started first, so a program the command opens shows on the screen.
            await self._display.start()
        async with self._operation() as client:
            return await self._run(client, argv, values, timeout)

    async def _run_argv(self, argv: list[str], *, env: Mapping[str, str], timeout: float | None) -> CommandResult:
        """Run `argv` without starting the display, as the display's own commands do."""
        async with self._operation() as client:
            return await self._run(client, argv, {**self._env, **env}, timeout)

    async def _run(
        self, client: RenderAsync, argv: list[str], env: Mapping[str, str], timeout: float | None
    ) -> CommandResult:
        cwd = await self._ensure_ready(client)
        assert self._ref is not None
        prepared = prepare_command(argv, working_dir=cwd, env=env, timeout=timeout)
        try:
            return await run_command(client, self._ref.id, prepared, timeout=timeout, stop_client=self._client)
        except RateLimitError:
            raise
        except ClientError as error:
            raise WorkspaceUnavailableError('Render sandbox is missing or access was rejected') from error
        except (WorkspaceTimeoutError, WorkspaceOutputLimitError, WorkspaceUnavailableError):
            raise
        except Exception as error:
            # After an uncertain stream, report a dead sandbox as unavailable. If the status check itself
            # fails, raise the stream error: the command may have run, so nothing may look retryable.
            try:
                async with asyncio.timeout(_OPERATION_TIMEOUT):  # noqa: TID251  (not converted to anyio yet)
                    sandbox = await client.sandboxes.from_id(self._ref.id)
            except SandboxNotFoundError as status_error:
                raise WorkspaceUnavailableError('Render sandbox is unavailable') from status_error
            except Exception as status_error:
                raise error from status_error
            if sandbox.status != 'running':
                raise WorkspaceUnavailableError(f'Render sandbox is {sandbox.status}') from error
            raise

    def _deadline(self, size: int) -> float:
        return _OPERATION_TIMEOUT + size / _MIN_BYTES_PER_SECOND

    async def _helper(self, client: RenderAsync, action: str, path: str, directory: str, size: int = 0) -> int:
        argv = ['python3', '-I', '-c', _HELPER, action, path, directory, str(size)]
        result = await self._run(client, argv, self._env, self._deadline(size))
        try:
            value = json.loads(result.stdout)
            if result.exit_code == 1 and type(value.get('errno')) is int:
                raise OSError(value['errno'], value.get('message', 'File operation failed'), path)
            if result.exit_code == 0 and type(value.get('size')) is int and value['size'] >= 0:
                return value['size']
        except (ValueError, AttributeError):
            pass
        raise WorkspaceError(f'Render file {action} returned an invalid result for {path!r}')

    async def _transfer(self, client: RenderAsync, path: str, data: bytes | None) -> bytes:
        if not path.startswith('/') or '\0' in path:
            raise ValueError('file path must be absolute and contain no NUL')
        await self._ensure_ready(client)
        ref = self._ref
        assert ref is not None
        # Known before dispatch, so cancellation before acknowledgement still permits
        # cleanup. Never put agent file bytes in command arguments or command output.
        remote = f'/tmp/.render-pydantic-{uuid4().hex}'
        try:
            size = await self._helper(client, 'read' if data is None else 'prepare', path, remote)
            content = await self._copy(client, ref.id, f'{remote}/data', data, size)
            if data is not None:
                await self._helper(client, 'commit', path, remote, len(data))
            return content
        except SandboxFileNotFoundError as error:
            raise FileNotFoundError(path) from error
        except SandboxNotFoundError as error:
            raise WorkspaceUnavailableError('Render sandbox is unavailable') from error
        except TimeoutError as error:
            raise WorkspaceTimeoutError(f'Render file transfer timed out for {path!r}') from error
        except RateLimitError:
            raise
        except (ClientError, SandboxDownloadError) as error:
            # A rejected request or an unsafe download; transient SDK errors propagate for durable engines to retry.
            raise WorkspaceError(f'Render file transfer failed for {path!r}') from error
        finally:
            # Shield bounded best-effort staging cleanup, preserving the original error.
            # Process death can leave staging until the owner terminates the sandbox.
            with anyio.move_on_after(_OPERATION_TIMEOUT, shield=True):
                try:
                    argv = ['python3', '-I', '-c', _HELPER, 'cleanup', path, remote]
                    await self._run(client, argv, self._env, _OPERATION_TIMEOUT)
                except Exception:
                    pass

    async def _copy(self, client: RenderAsync, sandbox_id: str, remote: str, data: bytes | None, size: int) -> bytes:
        """Download `remote` (`data` is `None`) or upload `data` to it through a local staging file."""
        directory = anyio.Path(await anyio.to_thread.run_sync(gettempdir)) / f'render-pydantic-{uuid4().hex}'
        try:
            # Finished even if the caller is cancelled, so the cleanup below cannot run before it.
            await run_to_completion(lambda: directory.mkdir(mode=0o700))
            local = directory / 'data'
            if data is not None:
                await local.write_bytes(data)
            # The public SDK has per-connection timeouts but no total file deadline.
            # Never retry an uncertain upload or hide failure with a shell fallback.
            async with asyncio.timeout(self._deadline(size if data is None else len(data))):  # noqa: TID251  (not converted to anyio yet)
                if data is not None:
                    await client.sandboxes.copy_to(sandbox_id, str(local), remote)
                    return b''
                await client.sandboxes.copy_from(sandbox_id, remote, str(local))
            # Reject a changed snapshot before allocating the returned bytes.
            if await local.is_symlink() or (await local.stat()).st_size != size:
                raise WorkspaceError('Render file download size did not match its snapshot')
            return await local.read_bytes()
        finally:
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(partial(shutil.rmtree, directory, ignore_errors=True))

    async def read_bytes(self, path: str) -> bytes:
        async with self._operation() as client:
            return await self._transfer(client, path, None)

    async def write_bytes(self, path: str, data: bytes) -> None:
        async with self._operation() as client:
            await self._transfer(client, path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self._shell.stat(path)

    async def list_dir(self, path: str) -> tuple[FileEntry, ...]:
        return await self._shell.list_dir(path)

    async def make_dir(self, path: str) -> None:
        await self._shell.make_dir(path)

    async def remove(self, path: str) -> None:
        await self._shell.remove(path)

    async def exists(self, path: str) -> bool:
        return await self._shell.exists(path)


async def terminate_sandbox(client: RenderAsync | None, sandbox_id: str) -> None:
    """Terminate a sandbox by ID; Render accepts an already terminated one, and an unknown ID is already gone."""
    require_asyncio(_ASYNCIO_ONLY)
    async with client_scope(client) as scope:
        try:
            await scope.sandboxes.terminate(sandbox_id)
        except SandboxNotFoundError:
            pass
        except RateLimitError:
            raise
        except ClientError as error:
            raise WorkspaceUnavailableError('Render rejected the termination; check the credentials') from error
