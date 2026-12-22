"""An Azure Container Apps sandbox behind Pydantic AI's `WorkspaceBackend` protocol.

SDK behavior verified against `azure-containerapps-sandbox` 1.0.0b2
(https://pypi.org/project/azure-containerapps-sandbox/), API version `2026-09-01-preview`, and checked on 2026-12-17
and 2026-12-18 against a live sandbox group in swedencentral:

- `SandboxGroupClient.create_sandbox` returns on HTTP 201 before the sandbox is `Running` (its state may still be
  `Creating`). When restoring from `snapshot_id`, the SDK sends only the snapshot reference and omits `cpu`,
  `memory`, `lifecycle`, and `labels`.
- `SandboxClient.ensure_running` resumes a stopped/suspended/idle sandbox and raises `RuntimeError` for transitional
  (`Creating`, `Stopping`) or terminal states, so transitional states are polled via `get()` first.
- `SandboxClient.exec` blocks until exit with no timeout, environment, stdin, or cancel API (and `start_exec_session`
  only guarantees closing the WebSocket, not terminating the remote process tree), so commands run detached via
  `_commands.py` and are stopped by verified process-group `SIGKILL`.
- Binary `read_bytes` and `write_bytes` use the native file API (streamed `BytesIO` to avoid aiohttp large-body
  warnings, resolving symlinks via `realpath` on refusal). Metadata operations (`stat`, `list_dir`, `make_dir`,
  `remove`, `exists`, `realpath`) delegate to core's `_ShellFilesystem` through a direct short-`exec` adapter.
- The SDK runs on asyncio only (aiohttp transport + `asyncio.timeout`). On the `ubuntu` image, `exec` and the file
  API both run with root's access.
"""

from __future__ import annotations

import base64
import io
import posixpath
import shlex
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    SupportsCommands,
    SupportsFilesystem,
    SupportsRealpath,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai.workspaces.workspace import _ShellFilesystem  # pyright: ignore[reportPrivateUsage]
from pydantic_ai_harness._workspace_provider import absolute_path, check_env, check_provider

from ._commands import run_command
from ._lifecycle import (
    DEFAULT_AUTO_SUSPEND_MODE,
    DEFAULT_AUTO_SUSPEND_SECONDS,
    DEFAULT_CPU,
    DEFAULT_DISK,
    DEFAULT_MEMORY,
    PROVIDER,
    REQUEST_TIMEOUT,
    AutoSuspendMode,
    SandboxSession,
    ServiceRequestError,
    check_create_options,
    destroy_sandbox,
    path_error,
)

if TYPE_CHECKING:
    from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient

    from pydantic_ai.workspaces import WorkspaceCommand

__all__ = (
    'DEFAULT_AUTO_SUSPEND_SECONDS',
    'DEFAULT_CPU',
    'DEFAULT_MEMORY',
    'PROVIDER',
    'AutoSuspendMode',
    'AzureContainerAppsSandboxBackend',
    'check_create_options',
    'destroy_sandbox',
)

# `rm -rf` on a large tree can exceed the standard short-command read timeout.
_REMOVE_TIMEOUT = 180


class _ShortExecAdapter(SupportsCommands):
    """Runs core `_ShellFilesystem` commands as single direct `sandbox.exec` calls instead of detached jobs."""

    def __init__(self, session: SandboxSession) -> None:
        self._session = session

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        line = command if isinstance(command, str) else shlex.join(command)
        read_timeout = timeout if timeout is not None else REQUEST_TIMEOUT

        async def op(sandbox: SandboxClient) -> CommandResult:
            result = await self._session.exec(sandbox, line, read_timeout=read_timeout)
            return CommandResult(exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr)

        return await self._session.run_with_resume(op)


class AzureContainerAppsSandboxBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem, SupportsRealpath):
    """An [Azure Container Apps sandbox](https://learn.microsoft.com/azure/container-apps/sandboxes-overview) as a Pydantic AI [`WorkspaceBackend`][pydantic_ai.workspaces.WorkspaceBackend].

    Commands and file operations run inside a microVM in an Azure Container Apps sandbox group, not on the host.

    Building one does no I/O. The first operation creates a sandbox, or attaches to the one `ref` names and resumes
    it if it is suspended; `get_sandbox()` returns its `SandboxClient`. The backend does not delete the sandbox:
    `AzureContainerAppsSandbox.destroy(ref)` does. A sandbox suspends when it is not used for `auto_suspend_seconds`,
    and the backend resumes it before the next operation after that long (or if Azure reports it is not running).

    The service cannot cancel a command or bound its run time, so each command runs detached in its own session with
    stdin at EOF and its output in files under `/tmp`, and the backend polls until it exits. A timeout or
    cancellation sends `SIGKILL` to its verified process group. The image needs a POSIX `sh` with the usual tools
    (`env`, `base64`, `head`, `tail`, `wc`, `dirname`, `mkdir`, `rm`, `find`, `readlink`) and `setsid`, which
    `ubuntu` has.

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
        resolved_disk = disk if disk_id is None and snapshot_id is None else None
        if resolved_disk is None and disk_id is None and snapshot_id is None:
            resolved_disk = DEFAULT_DISK
        self._env = dict(env or {})
        self._session = SandboxSession(
            self,
            client=client,
            ref=ref,
            disk=resolved_disk,
            disk_id=disk_id,
            snapshot_id=snapshot_id,
            cpu=cpu if cpu is not None else DEFAULT_CPU,
            memory=memory if memory is not None else DEFAULT_MEMORY,
            auto_suspend_seconds=(
                auto_suspend_seconds if auto_suspend_seconds is not None else DEFAULT_AUTO_SUSPEND_SECONDS
            ),
            auto_suspend_mode=auto_suspend_mode if auto_suspend_mode is not None else DEFAULT_AUTO_SUSPEND_MODE,
            working_dir=absolute_path('working_dir', working_dir),
        )
        self._shell = _ShellFilesystem(_ShortExecAdapter(self._session))

    @property
    def ref(self) -> WorkspaceRef | None:
        """Identity of the sandbox, or `None` before one has been created."""
        return self._session.ref

    async def get_sandbox(self) -> SandboxClient:
        """Return the sandbox's `SandboxClient`, for features the workspace API does not cover, such as snapshots.

        On a backend with no sandbox yet this creates one, or attaches to the one `ref` names and resumes it.
        Attaching to a sandbox that no longer exists raises `WorkspaceUnavailableError`; nothing is created in its
        place. The returned client shares this backend's connection, so it stays valid until the run ends or `aclose()`
        is called; pass `client=` to share a connection across runs or after a run ends.
        """
        if self._session.client is None and self._session.close_after_operation:
            raise UserError(
                'Cannot return a live SandboxClient after the run closed its connection; pass `client=` to '
                '`AzureContainerAppsSandbox`, or create an attached backend with `capability.backend(ref)` and close '
                'it with `aclose()`.'
            )
        async with self._session.operation():
            return await self._session.acquire()

    async def aclose(self) -> None:
        """Close the `SandboxGroupClient` this backend opened for itself.

        A client passed as `client=` is left alone, and the sandbox keeps running until it suspends. A later operation
        opens a new client and attaches by `ref`. `AzureContainerAppsSandbox` calls this when the run that used the
        backend ends.
        """
        await self._session.aclose()

    async def working_dir(self) -> str:
        """The canonical absolute directory commands start in, resolved once per attachment with `pwd -P`."""
        async with self._session.operation():
            return await self._session.working_dir()

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Run a command detached, poll until it exits, and return its output; stop it on timeout or cancellation."""
        async with self._session.operation():
            return await run_command(self._session, command, shell=shell, base_env=self._env, env=env, timeout=timeout)

    async def read_bytes(self, path: str) -> bytes:
        async with self._session.operation():
            # Verify regular file BEFORE calling `read_file`: live Azure's file API blocks on FIFOs and `/dev/zero`.
            quoted = shlex.quote(path)
            probe = await self._session.run_with_resume(
                lambda sandbox: self._session.exec(
                    sandbox,
                    f'[ -d {quoted} ] && exit 21; [ -f {quoted} ] && exit 0; [ -e {quoted} ] && exit 23; exit 2',
                )
            )
            if probe.exit_code == 21:
                raise IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {path!r}')
            if probe.exit_code == 23:
                raise OSError(f'Not a regular file in the Azure Container Apps sandbox: {path!r}')
            if probe.exit_code == 2:
                raise FileNotFoundError(f'No such file or directory in the Azure Container Apps sandbox: {path!r}')
            return await self._session.run_with_resume(
                lambda sandbox: self._session.call_file(
                    sandbox, path, lambda: sandbox.read_file(path, read_timeout=REQUEST_TIMEOUT, retry_total=0)
                )
            )

    async def write_bytes(self, path: str, data: bytes) -> None:
        async with self._session.operation():
            try:
                await self._write_native(path, data)
                return
            except (FileExistsError, WorkspaceError, ServiceRequestError):
                cause = await self._classify_write_failure(path)
                if cause is not None:
                    raise cause from None
                raise
            except OSError as error:
                # Azure's file API refuses writes whose last component is a symlink: resolve leaf links once
                # without lexically collapsing `..` across non-directories.
                if 'symbolic links' not in str(error).lower():
                    raise
                target = await self._resolve_symlink_target(path)
                if target == path:
                    raise
            try:
                await self._write_native(target, data, shown=path)
            except (OSError, WorkspaceError, ServiceRequestError):
                cause = await self._classify_write_failure(target, shown=path)
                if cause is not None:
                    raise cause from None
                raise

    async def _resolve_symlink_target(self, path: str) -> str:
        """Follow leaf symlinks up to 40 hops without collapsing `..` across non-directory segments."""
        script = (
            f'p={shlex.quote(path)}; n=0; '
            'while [ -L "$p" ] && [ "$n" -lt 40 ]; do '
            't=$(readlink -- "$p") || exit 1; '
            'case "$t" in /*) p=$t;; *) p=$(dirname -- "$p")/$t;; esac; '
            'n=$((n+1)); done; '
            '[ "$n" -lt 40 ] || exit 40; '
            'printf %s "$p" | base64 | tr -d "\\n"'
        )
        result = await self._session.run_with_resume(lambda sandbox: self._session.exec(sandbox, script))
        if result.exit_code == 40:
            raise OSError(f'Too many levels of symbolic links in the Azure Container Apps sandbox: {path!r}')
        return base64.b64decode(result.stdout.strip()).decode(errors='surrogateescape')

    async def _write_native(self, path: str, data: bytes, *, shown: str | None = None) -> None:
        # Streamed: aiohttp warns that sending a large `bytes` body at once can hold up the event loop.
        await self._session.run_with_resume(
            lambda sandbox: self._session.call_file(
                sandbox,
                shown or path,
                lambda: sandbox.write_file(
                    path,
                    io.BytesIO(data),  # pyright: ignore[reportArgumentType]
                    create_dirs=True,
                    read_timeout=REQUEST_TIMEOUT,
                    retry_total=0,
                ),
            )
        )

    async def _classify_write_failure(self, path: str, *, shown: str | None = None) -> OSError | None:
        """Distinguish directory, non-directory parent, or FIFO/device failures when the file API drops or refuses."""
        label = shown or path
        quoted = shlex.quote(path)
        script = (
            f'p={quoted}; [ -d "$p" ] && exit 21; d=$(dirname -- "$p"); '
            'while [ "$d" != / ] && [ "$d" != . ]; do [ -e "$d" ] && { [ -d "$d" ] || exit 20; break; }; '
            'd=$(dirname -- "$d"); done; [ -e "$p" ] && [ ! -f "$p" ] && exit 23; exit 0'
        )
        try:
            result = await self._session.run_with_resume(lambda sandbox: self._session.exec(sandbox, script))
        except Exception:
            return None
        if result.exit_code == 21:
            return IsADirectoryError(f'Is a directory in the Azure Container Apps sandbox: {label!r}')
        if result.exit_code == 20:
            return NotADirectoryError(f'Not a directory in the Azure Container Apps sandbox: {label!r}')
        if result.exit_code == 23:
            return OSError(f'Not a regular file in the Azure Container Apps sandbox: {label!r}')
        return None

    async def stat(self, path: str) -> FileEntry:
        async with self._session.operation():
            return await self._shell.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        async with self._session.operation():
            return await self._shell.list_dir(path)

    async def make_dir(self, path: str) -> None:
        async with self._session.operation():
            await self._shell.make_dir(path)

    async def remove(self, path: str) -> None:
        async with self._session.operation():
            # Pin the physical parent, verify the root guard, and delete relative to it in one shell request
            # so a concurrent parent symlink swap cannot redirect `rm -rf` onto the workspace root.
            root = await self._session.working_dir()
            resolved_path = path if posixpath.isabs(path) else posixpath.join(root, path)
            quoted = shlex.quote(resolved_path)
            root_quoted = shlex.quote(root)
            parent_expr = shlex.quote(posixpath.dirname(resolved_path) or '/')
            leaf = posixpath.basename(resolved_path)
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
            result = await self._session.run_with_resume(
                lambda sandbox: self._session.exec(sandbox, script, read_timeout=_REMOVE_TIMEOUT)
            )
            if result.exit_code == 2:
                raise FileNotFoundError(f'No such file or directory in the Azure Container Apps sandbox: {path!r}')
            if result.exit_code == 3:
                raise ValueError('cannot remove the workspace root or its ancestor')
            if result.exit_code != 0:
                raise path_error(result.stderr, path) or WorkspaceError(
                    f'Could not remove {path!r}: {result.stderr.strip()}'
                )

    async def exists(self, path: str) -> bool:
        async with self._session.operation():
            return await self._shell.exists(path)

    async def realpath(self, path: str) -> str:
        async with self._session.operation():
            return await self._shell.realpath(path)
