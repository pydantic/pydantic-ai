from __future__ import annotations

import os
import posixpath
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import anyio

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.durable_exec._workspace import workspace_create_token
from pydantic_ai.workspaces import (
    CommandResult,
    FileEntry,
    ReadOnlyWorkspace,
    SupportsCommands,
    SupportsFilesystem,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai.workspaces._host import HostWorkspaceBackend


def _add_parent_directories(directories: set[str], path: str) -> None:
    parent = posixpath.dirname(path)
    while parent not in ('', '/'):
        directories.add(parent)
        parent = posixpath.dirname(parent)
    directories.add('/')


def _write(files: dict[str, bytes], directories: set[str], path: str, data: bytes) -> None:
    if path in directories:
        raise IsADirectoryError(path)
    _add_parent_directories(directories, path)
    files[path] = data


def _stat(files: dict[str, bytes], directories: set[str], path: str) -> FileEntry:
    if path in files:
        return FileEntry(name=posixpath.basename(path), path=path, is_dir=False, size=len(files[path]))
    if path in directories:
        return FileEntry(name=posixpath.basename(path), path=path, is_dir=True, size=None)
    raise FileNotFoundError(path)


def _list_dir(files: dict[str, bytes], directories: set[str], path: str) -> list[FileEntry]:
    if path in files:
        raise NotADirectoryError(path)
    if path not in directories:
        raise FileNotFoundError(path)
    entries = [
        FileEntry(name=posixpath.basename(file), path=file, is_dir=False, size=len(data))
        for file, data in files.items()
        if posixpath.dirname(file) == path
    ]
    entries.extend(
        FileEntry(name=posixpath.basename(directory), path=directory, is_dir=True, size=None)
        for directory in directories
        if directory != path and posixpath.dirname(directory) == path
    )
    return sorted(entries, key=lambda entry: entry.name)


def _make_dir(files: dict[str, bytes], directories: set[str], path: str) -> None:
    if path in files:
        raise FileExistsError(path)
    _add_parent_directories(directories, path)
    directories.add(path)


_WORKING_DIR = '/workspace'


def _remove(files: dict[str, bytes], directories: set[str], path: str, working_dir: str) -> None:
    # Like real backends, never remove the working directory or one of its ancestors.
    if path == working_dir or working_dir.startswith(f'{path.rstrip("/")}/'):
        raise ValueError('cannot remove the workspace root or its ancestor')
    if path in files:
        del files[path]
        return
    if path not in directories:
        raise FileNotFoundError(path)
    prefix = f'{path.rstrip("/")}/'
    for file in [file for file in files if file.startswith(prefix)]:
        del files[file]
    directories.difference_update(
        {directory for directory in directories if directory == path or directory.startswith(prefix)}
    )


class FakeWorkspace(WorkspaceBackend, SupportsCommands, SupportsFilesystem):
    """A lazy in-memory backend with the optional native filesystem.

    Without a ref, the first operation counts as creating the environment and sets the ref; with
    one, it counts as attaching. The environment is the object itself, so attaching always
    succeeds; `InMemoryProvider` below is the fake for a ref that can be gone.
    """

    def __init__(self, name: str, files: dict[str, bytes] | None = None, *, ref: WorkspaceRef | None = None) -> None:
        self.name = name
        self._ref = ref
        self._ready = False
        self._lock = anyio.Lock()
        self.create_calls = 0
        self.attach_calls = 0
        self.commands: list[str | Sequence[str]] = []
        self.files = files if files is not None else {}
        self.directories = {'/workspace'}
        for path in self.files:
            _add_parent_directories(self.directories, path)

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._ref

    async def ensure_ready(self) -> None:
        async with self._lock:
            if self._ready:
                return
            await anyio.sleep(0)
            if self._ref is None:
                self.create_calls += 1
                self._ref = WorkspaceRef(provider='fake', id=f'fake-{self.name}')
            else:
                self.attach_calls += 1
            self._ready = True

    async def run(
        self,
        command: str | Sequence[str],
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        await self.ensure_ready()
        self.commands.append(command)
        return CommandResult(exit_code=0, stdout='connected', stderr='')

    async def working_dir(self) -> str:
        await self.ensure_ready()
        return _WORKING_DIR

    async def read_bytes(self, path: str) -> bytes:
        await self.ensure_ready()
        if path in self.directories:
            raise IsADirectoryError(path)
        try:
            return self.files[path]
        except KeyError:
            raise FileNotFoundError(path) from None

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self.ensure_ready()
        _write(self.files, self.directories, path, data)

    async def stat(self, path: str) -> FileEntry:
        await self.ensure_ready()
        return _stat(self.files, self.directories, path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        await self.ensure_ready()
        return _list_dir(self.files, self.directories, path)

    async def make_dir(self, path: str) -> None:
        await self.ensure_ready()
        _make_dir(self.files, self.directories, path)

    async def remove(self, path: str) -> None:
        await self.ensure_ready()
        _remove(self.files, self.directories, path, _WORKING_DIR)

    async def exists(self, path: str) -> bool:
        await self.ensure_ready()
        return path in self.files or path in self.directories

    async def realpath(self, path: str) -> str:
        # The environment has no symlinks, so resolving a path only normalizes it.
        await self.ensure_ready()
        return posixpath.normpath(path)


class _FilesystemWorkspaceBackend(WorkspaceBackend, SupportsFilesystem, Protocol):
    pass


class FilesystemOnlyWorkspaceBackend(WorkspaceBackend, SupportsFilesystem):
    """Expose a backend's native filesystem without command execution or any optional method."""

    def __init__(self, inner: _FilesystemWorkspaceBackend) -> None:
        self.inner = inner

    @property
    def ref(self) -> WorkspaceRef | None:
        return self.inner.ref

    async def working_dir(self) -> str:
        return await self.inner.working_dir()

    async def read_bytes(self, path: str) -> bytes:
        return await self.inner.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self.inner.write_bytes(path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self.inner.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return await self.inner.list_dir(path)

    async def make_dir(self, path: str) -> None:
        await self.inner.make_dir(path)

    async def remove(self, path: str) -> None:
        await self.inner.remove(path)

    async def exists(self, path: str) -> bool:
        return await self.inner.exists(path)


class RecordingWorkspaceBackend(WorkspaceBackend, SupportsCommands):
    """A command-only backend with no `SupportsFilesystem`, bound to an existing environment.

    It takes the ref it is bound to rather than deriving one from a name: a ref names an
    environment that exists, so a backend never invents one ahead of creating anything.
    """

    def __init__(self, ref: WorkspaceRef) -> None:
        self._ref = ref
        self.commands: list[str | Sequence[str]] = []

    @property
    def ref(self) -> WorkspaceRef:
        return self._ref

    async def run(
        self,
        command: str | Sequence[str],
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.commands.append(command)
        return CommandResult(exit_code=0, stdout='connected', stderr='')

    async def working_dir(self) -> str:
        return _WORKING_DIR


class _CommandWorkspaceBackend(WorkspaceBackend, SupportsCommands, Protocol):
    pass


class RunOnlyWorkspaceBackend(WorkspaceBackend, SupportsCommands):
    """Hide an inner backend's optional methods to exercise the shell portability path."""

    def __init__(self, inner: _CommandWorkspaceBackend) -> None:
        self.inner = inner
        self.commands: list[WorkspaceCommand] = []

    @property
    def ref(self) -> WorkspaceRef | None:
        return self.inner.ref

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.commands.append(command)
        return await self.inner.run(command, shell=shell, env=env, timeout=timeout)

    async def working_dir(self) -> str:
        return await self.inner.working_dir()


def ref_workspace(ref: WorkspaceRef) -> Workspace:
    return Workspace(RecordingWorkspaceBackend(ref))


class ConnectOnlyWorkspaceCapability(AbstractCapability[Any]):
    """Supplies a run-only backend for the requested ref."""

    id = 'connect_only_workspace'

    def __init__(self) -> None:
        self.ids: list[str] = []
        self.backends: list[RecordingWorkspaceBackend] = []

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if ref is None:
            return None
        self.ids.append(ref.id)
        backend = RecordingWorkspaceBackend(ref)
        self.backends.append(backend)
        return backend


class WorkspaceCapability(AbstractCapability[Any]):
    id = 'workspace'

    def __init__(self, backend: FakeWorkspace | None = None) -> None:
        self.backend = backend or FakeWorkspace('capability')
        self.refs: list[WorkspaceRef | None] = []

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
        self.refs.append(ref)
        return self.backend


class DecliningWorkspaceCapability(AbstractCapability[Any]):
    def __init__(self) -> None:
        self.calls = 0

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> None:
        self.calls += 1
        return None


class InMemoryProvider:
    """A fake remote provider: environments live here, so a backend built anywhere can reattach by ref.

    A `WorkspaceRef` names an environment held by the provider, not a backend object, the way a real
    provider's does; a backend with no ref creates an environment on first use and takes its ref.
    """

    def __init__(
        self, name: str = 'fake', *, in_unit: Callable[[], bool] | None = None, named_creates: bool = False
    ) -> None:
        self.name = name
        # Under a durable engine: whether the caller is inside a durable unit, the only place a remote
        # environment may be reached from.
        self.in_unit = in_unit
        # Whether an environment created inside a durable `ensure` with a create token is named from it, the
        # way a sandbox backend names one, so a create under a name that exists finds that environment.
        self.named_creates = named_creates
        self.crash_after_create: BaseException | None = None
        """Raised once, after the next create commits and before the backend records its ref."""
        self.environments: dict[str, dict[str, bytes]] = {}
        self.directories: dict[str, set[str]] = {}
        self.log: list[str] = []

    def reset(self) -> None:
        self.environments.clear()
        self.directories.clear()
        self.log.clear()
        self.crash_after_create = None

    def create_environment(self) -> str:
        """Create an environment and return its ID, as a provider's create call does."""
        token = workspace_create_token() if self.named_creates else None
        if token is None:
            env_id = f'env-{len(self.environments) + 1}'
        else:
            env_id = f'env-{token[:8]}'
            if env_id in self.environments:
                self.log.append(f'found:{env_id}')
                return env_id
        self.environments[env_id] = {}
        self.directories[env_id] = {'/remote'}
        self.log.append(f'create:{env_id}')
        if (crash := self.crash_after_create) is not None:
            self.crash_after_create = None
            raise crash
        return env_id

    def backend(self, ref: WorkspaceRef | None) -> ProviderBackend:
        return ProviderBackend(self, ref)

    def capability(self, *, read_only: bool = False) -> ProviderWorkspaces:
        return ProviderWorkspaces(self, read_only=read_only)


class ProviderBackend(WorkspaceBackend, SupportsCommands, SupportsFilesystem):
    def __init__(self, provider: InMemoryProvider, ref: WorkspaceRef | None) -> None:
        self._provider = provider
        self._ref = ref
        self.attached = False

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._ref

    async def _files(self) -> dict[str, bytes]:
        await anyio.sleep(0)
        provider = self._provider
        assert provider.in_unit is None or provider.in_unit(), 'the environment was reached outside a durable unit'
        if self._ref is None:
            self._ref = WorkspaceRef(provider=provider.name, id=provider.create_environment())
        elif self._ref.id not in provider.environments:
            raise WorkspaceUnavailableError(f'environment {self._ref.id!r} does not exist')
        elif not self.attached:
            provider.log.append(f'attach:{self._ref.id}')
        self.attached = True
        files = provider.environments[self._ref.id]
        directories = provider.directories.setdefault(self._ref.id, {'/remote'})
        for path in files:
            _add_parent_directories(directories, path)
        return files

    def _directories(self) -> set[str]:
        assert self._ref is not None
        return self._provider.directories[self._ref.id]

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if isinstance(command, str) != shell:
            raise TypeError('a shell string needs `shell=True`, an argv sequence needs `shell=False`')
        await self._files()
        return CommandResult(exit_code=0, stdout=f'ran:{" ".join(command)}', stderr='')

    async def working_dir(self) -> str:
        await self._files()
        return '/remote'

    async def read_bytes(self, path: str) -> bytes:
        files = await self._files()
        if path in self._directories():
            raise IsADirectoryError(path)
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    async def write_bytes(self, path: str, data: bytes) -> None:
        files = await self._files()
        _write(files, self._directories(), path, data)

    async def stat(self, path: str) -> FileEntry:
        files = await self._files()
        return _stat(files, self._directories(), path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        files = await self._files()
        return _list_dir(files, self._directories(), path)

    async def make_dir(self, path: str) -> None:
        files = await self._files()
        _make_dir(files, self._directories(), path)

    async def remove(self, path: str) -> None:
        files = await self._files()
        _remove(files, self._directories(), path, await self.working_dir())

    async def exists(self, path: str) -> bool:
        files = await self._files()
        return path in files or path in self._directories()

    async def realpath(self, path: str) -> str:
        # The environment has no symlinks, so resolving a path only normalizes it.
        await self._files()
        return posixpath.normpath(path)


class ProviderWorkspaces(AbstractCapability[Any]):
    """Supplies `InMemoryProvider` environments: a fresh one without a ref, the named one with."""

    def __init__(self, provider: InMemoryProvider, *, read_only: bool = False) -> None:
        self.provider = provider
        self.read_only = read_only

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        if ref is not None and ref.provider != self.provider.name:
            return None
        backend = self.provider.backend(ref)
        return ReadOnlyWorkspace(Workspace(backend)) if self.read_only else backend


class LoggedWorkspace(AbstractCapability[Any]):
    """Supplies the files in `root` as a remote workspace would, logging each lookup and read by method and path.

    `on_call` runs in each of them first, so a test can order them, fail one or stop the process at one.
    """

    def __init__(self, root: Path, on_call: Callable[[tuple[str, str]], Awaitable[None]] | None = None) -> None:
        self.root = root.resolve()
        self.calls: list[tuple[str, str]] = []
        self._on_call = on_call

    async def log(self, method: str, path: str) -> None:
        call = (method, posixpath.relpath(path, self.root.as_posix()))
        self.calls.append(call)
        if self._on_call is not None:
            await self._on_call(call)

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        return _LoggedWorkspaceBackend(self)


class _LoggedWorkspaceBackend(HostWorkspaceBackend):
    # Not a `LocalWorkspaceBackend`, so it counts as a workspace on another machine.
    _provider = 'logged'
    _inherited_env = ()

    def __init__(self, capability: LoggedWorkspace) -> None:
        super().__init__(working_dir=capability.root)
        self._capability = capability

    def _open_for_read(self, target: Path) -> int:
        return os.open(target, os.O_RDONLY)

    async def exists(self, path: str) -> bool:
        await self._capability.log('exists', path)
        return await super().exists(path)

    async def realpath(self, path: str) -> str:
        await self._capability.log('realpath', path)
        return await super().realpath(path)

    async def stat(self, path: str) -> FileEntry:
        await self._capability.log('stat', path)
        return await super().stat(path)

    async def read_bytes(self, path: str) -> bytes:
        await self._capability.log('read_bytes', path)
        return await super().read_bytes(path)
