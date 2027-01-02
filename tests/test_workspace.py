"""Tests for the workspace interface and its lazy backend contract."""

from __future__ import annotations

import asyncio
import base64
import math
import ntpath
import os
import posixpath
import re
import shutil
import stat
import sys
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import anyio
import anyio.to_thread
import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, RunContext, UserError, capture_run_messages
from pydantic_ai.capabilities import (
    AbstractCapability,
    CombinedCapability,
    DynamicCapability,
    LocalWorkspace,
    WindowsWorkspace,
    WrapperCapability,
)
from pydantic_ai.exceptions import ApprovalRequired, PydanticAIDeprecationWarning
from pydantic_ai.messages import (
    Authority,
    BinaryContent,
    BinaryImage,
    FunctionToolResultEvent,
    ModelMessage,
    ModelMessagesTypeAdapter,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import DeferredToolRequests, DeferredToolResults, ToolApproved
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    CommandResult,
    FileEntry,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    SupportsCommands,
    SupportsFilesystem,
    UnavailableWorkspace,
    WindowsWorkspaceBackend,
    Workspace,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspacePlatform,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceUnavailableError,
    WrapperWorkspace,
    _host as host_module,  # pyright: ignore[reportPrivateUsage]
    lowest_authority_under,
)
from pydantic_ai.workspaces.workspace import workspace_layers

from ._timeouts import READINESS_WAIT_TIMEOUT
from .conftest import IsStr
from .workspace_fakes import (
    ConnectOnlyWorkspaceCapability,
    DecliningWorkspaceCapability,
    FakeWorkspace,
    FilesystemOnlyWorkspaceBackend,
    InMemoryProvider,
    RunOnlyWorkspaceBackend,
    WorkspaceCapability,
)

posix_only = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')


@pytest.mark.parametrize('timeout', [-1, 0, math.nan, math.inf, '5'])
async def test_facade_rejects_invalid_timeout_before_backend(timeout: Any) -> None:
    with pytest.raises(ValueError, match='timeout must be a positive finite number or None'):
        await Workspace(FakeWorkspace('invalid-timeout')).run(['true'], timeout=timeout)


async def test_wrapper_overrides_apply_to_text_reads():
    backend = FakeWorkspace('wrapper')

    class ReadingWrapper(WrapperWorkspace):
        async def read_bytes(self, path: str) -> bytes:
            return b'outer\nvalue\n'

    workspace = ReadingWrapper(Workspace(backend))
    assert await workspace.read_text('file.txt') == 'outer\nvalue\n'


async def test_wrapper_overrides_apply_to_text_writes():
    backend = FakeWorkspace('wrapper')
    writes: list[tuple[str, bytes]] = []

    class WritingWrapper(WrapperWorkspace):
        async def write_bytes(self, path: str, data: bytes) -> None:
            writes.append((path, data))

    workspace = WritingWrapper(Workspace(backend))
    await workspace.write_text('file.txt', 'outer')
    assert writes == [('file.txt', b'outer')]
    assert backend.files == {}


async def test_read_file_types_the_content_by_extension() -> None:
    """In-memory fake workspace: no provider request, so nothing to record."""
    workspace = Workspace(
        FakeWorkspace(
            'read-file',
            {'/workspace/out/chart.png': b'png', '/workspace/report.xlsx': b'xlsx', '/workspace/blob': b'raw'},
        )
    )

    assert await workspace.read_file('out/chart.png') == BinaryImage(data=b'png', media_type='image/png')
    assert await workspace.read_file('/workspace/report.xlsx') == BinaryContent(
        data=b'xlsx', media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    assert await workspace.read_file('blob') == BinaryContent(data=b'raw', media_type='application/octet-stream')


async def test_read_file_reads_through_wrapper_overrides() -> None:
    """In-memory fake workspace: no provider request, so nothing to record."""

    class ReadingWrapper(WrapperWorkspace):
        async def read_bytes(self, path: str) -> bytes:
            return b'outer'

    workspace = ReadingWrapper(Workspace(FakeWorkspace('wrapper', {'/workspace/notes.md': b'inner'})))
    assert await workspace.read_file('notes.md') == BinaryContent(data=b'outer', media_type='text/markdown')


async def test_read_file_gets_a_file_out_after_the_run() -> None:
    """`FunctionModel` run on a fake workspace: no provider request, so nothing to record."""

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('plot', {})])
        return ModelResponse(parts=[TextPart('[Download the chart](sandbox:/workspace/chart.png)')])

    agent = Agent(FunctionModel(model), capabilities=[WorkspaceCapability()])

    @agent.tool
    async def plot(ctx: RunContext) -> str:
        await ctx.workspace.write_bytes('chart.png', b'png')
        return 'Saved chart.png'

    result = await agent.run('Plot it.')
    assert await result.workspace.read_file('/workspace/chart.png') == BinaryImage(data=b'png', media_type='image/png')


async def test_stacked_wrappers_preserve_delegation_identity_and_refs():
    ref = WorkspaceRef(provider='fake', id='stacked')
    backend = FakeWorkspace('wrapper', {'/workspace/file.txt': b'inner'}, ref=ref)
    inner = WrapperWorkspace(Workspace(backend))
    outer = WrapperWorkspace(inner)

    assert outer.wrapped is inner
    assert outer.backend is backend
    assert Workspace(outer).backend is backend
    assert outer.ref == ref

    events: list[str] = []

    class LoggedWorkspace(WrapperWorkspace):
        def __init__(self, wrapped: Workspace, name: str):
            super().__init__(wrapped)
            self.name = name

        async def read_bytes(self, path: str) -> bytes:
            events.append(f'{self.name} before')
            data = await self.wrapped.read_bytes(path)
            events.append(f'{self.name} after')
            return data

    inner_logged = LoggedWorkspace(Workspace(backend), 'inner')
    outer_logged = LoggedWorkspace(inner_logged, 'outer')
    assert events == []
    assert await outer_logged.read_text('file.txt') == 'inner'
    assert events == ['outer before', 'inner before', 'inner after', 'outer after']


def _tool_call_model(tool_name: str = 'probe') -> FunctionModel:
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name, {})])
        return ModelResponse(parts=[TextPart('done')])

    return FunctionModel(model)


async def test_resolve_normalizes_paths_against_the_working_directory() -> None:
    workspace = Workspace(FakeWorkspace('resolve'))

    assert await workspace.resolve('sub/../notes.txt') == '/workspace/notes.txt'
    assert await workspace.resolve('/abs/./x') == '/abs/x'
    assert await workspace.resolve('x', base='/elsewhere') == '/elsewhere/x'


async def test_resolve_rejects_a_relative_base() -> None:
    with pytest.raises(ValueError, match="base must be an absolute path, got 'relative'"):
        await Workspace(FakeWorkspace('resolve')).resolve('file.txt', base='relative')


@posix_only
@pytest.mark.parametrize(
    'path',
    [
        'dir_link/missing/new.txt',
        'file_link',
        # `..` climbs from the link's target, where the kernel would, not from the link's own directory.
        'dir_link/..',
        # A missing component is climbed out of, and the symlink after it still resolves.
        'missing/../dir_link/escape.txt',
        # A target whose name ends in a newline must not collapse onto its sibling without one.
        'newline_link/escape.txt',
        'dangling_link',
        'deep_dangling_link/x',
        '/pydantic-ai-missing/file.txt',
    ],
)
@pytest.mark.parametrize('native', [True, False], ids=['native', 'shell'])
async def test_realpath_resolves_symlinks_the_way_the_environment_does(tmp_path: Path, native: bool, path: str) -> None:
    """Native and shell-derived `realpath` both agree with `os.path.realpath(strict=False)`."""
    data = tmp_path / 'elsewhere' / 'data'
    data.mkdir(parents=True)
    (data / 'file.txt').write_text('x')
    (tmp_path / 'safe\n').mkdir()
    root = tmp_path / 'safe'
    root.mkdir()
    (root / 'dir_link').symlink_to(data)
    (root / 'file_link').symlink_to(data / 'file.txt')
    (root / 'newline_link').symlink_to(tmp_path / 'safe\n')
    (root / 'dangling_link').symlink_to(tmp_path / 'gone.txt')
    (root / 'deep_dangling_link').symlink_to(tmp_path / 'gone' / 'deeper')
    backend = LocalWorkspaceBackend(root)
    workspace = Workspace(backend if native else RunOnlyWorkspaceBackend(backend))

    assert await workspace.realpath(path) == os.path.realpath(root.resolve() / path)


@posix_only
@pytest.mark.parametrize('native', [True, False], ids=['native', 'shell'])
async def test_realpath_of_resolve_names_the_file_a_file_method_opens(tmp_path: Path, native: bool) -> None:
    """File methods collapse `..` as text, so `realpath(resolve(p))`, not `realpath(p)`, names the file they open."""
    root = tmp_path / 'root'
    (root / 'a' / 'b').mkdir(parents=True)
    (root / 'inlink').symlink_to(root / 'a' / 'b')
    (tmp_path / 'x').write_text('beside the root')
    (root / 'x').write_text('inside the root')
    backend = LocalWorkspaceBackend(root)
    workspace = Workspace(backend if native else RunOnlyWorkspaceBackend(backend))
    path = 'inlink/../../x'

    assert await workspace.read_text(path) == 'beside the root'
    assert await workspace.realpath(await workspace.resolve(path)) == str((tmp_path / 'x').resolve())
    # On the raw path, `..` climbs from the link's target, as a command would.
    assert await workspace.realpath(path) == str((root / 'x').resolve())


@posix_only
async def test_run_rejects_an_empty_argv(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='command must not be empty'):
        await Workspace(LocalWorkspaceBackend(tmp_path)).run([])


@posix_only
@pytest.mark.parametrize('native', [True, False], ids=['native', 'shell'])
async def test_run_starts_in_cwd(tmp_path: Path, native: bool) -> None:
    odd = "-d $x 'q'"
    (tmp_path / 'sub' / odd).mkdir(parents=True)
    (tmp_path / 'file.txt').write_text('x')
    backend = LocalWorkspaceBackend(tmp_path)
    workspace = Workspace(backend if native else RunOnlyWorkspaceBackend(backend))
    root = tmp_path.resolve()

    assert (await workspace.run(['pwd'], cwd='sub')).stdout == f'{root / "sub"}\n'
    assert (await workspace.run('pwd', shell=True, cwd=str(root / 'sub' / odd))).stdout == f'{root / "sub" / odd}\n'
    assert (await workspace.run(['pwd'])).stdout == f'{root}\n'
    assert (await WrapperWorkspace(workspace).run(['pwd'], cwd='sub')).stdout == f'{root / "sub"}\n'
    assert (await workspace.run(['sh', '-c', 'exit 7'], cwd='sub')).exit_code == 7
    missing = await workspace.run(['pydantic-ai-missing-program'], cwd='sub', env={'PATH': '/usr/bin:/bin'})
    assert missing.exit_code == 127
    assert (await workspace.run(['/bin/pwd'], cwd='sub', env={'PATH': '/nonexistent'})).stdout == f'{root / "sub"}\n'
    with pytest.raises(FileNotFoundError):
        await workspace.run(['pwd'], cwd='missing')
    with pytest.raises(NotADirectoryError):
        await workspace.run(['pwd'], cwd='file.txt')
    with pytest.raises(TypeError):
        await workspace.run('pwd', cwd='missing')
    with pytest.raises(TypeError):
        await workspace.run(['pwd'], shell=True, cwd='missing')


@posix_only
async def test_shell_read_output_limit_names_file_operation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / 'large').write_bytes(b'x' * (80 * 1024))
    monkeypatch.setattr(host_module, '_MAX_CAPTURE_BYTES', 50 * 1024)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    with pytest.raises(WorkspaceError, match='shell filesystem read exceeded command output limit'):
        await workspace.read_bytes('large')


@posix_only
async def test_shell_listing_output_limit_names_listing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(400):
        (tmp_path / (f'file-{index:04d}-' + 'x' * 100)).write_bytes(b'')
    monkeypatch.setattr(host_module, '_MAX_CAPTURE_BYTES', 50 * 1024)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    with pytest.raises(WorkspaceError, match='shell filesystem listing exceeded command output limit'):
        await workspace.list_dir('.')


@posix_only
async def test_shell_listing_larger_than_command_output_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for index in range(600):
        (tmp_path / (f'file-{index:04d}-' + 'x' * 100)).write_bytes(b'')
    monkeypatch.setattr(host_module, '_MAX_CAPTURE_BYTES', 120 * 1024)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    assert len(await workspace.list_dir('.')) == 600


@posix_only
async def test_shell_listing_uses_configured_temporary_directory(tmp_path: Path) -> None:
    temporary = tmp_path / 'temp'
    temporary.mkdir()

    class TemporaryBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            assert '/tmp/.pydantic-ai-' not in str(command)
            return await super().run(command, shell=shell, env={'TMPDIR': str(temporary)}, timeout=timeout)

    workspace = Workspace(TemporaryBackend(LocalWorkspaceBackend(tmp_path)))
    assert [entry.name for entry in await workspace.list_dir('.')] == ['temp']
    assert list(temporary.iterdir()) == []


@posix_only
async def test_shell_listing_removes_scratch_file_on_cancel(tmp_path: Path) -> None:
    started = asyncio.Event()
    temporary = tmp_path / 'temp'
    temporary.mkdir()

    class InterruptedBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if isinstance(command, str) and 'find ' in command:
                match = re.search(r'\.pydantic-ai-[a-f0-9]+\.list', command)
                assert match is not None
                await anyio.to_thread.run_sync((temporary / match.group()).write_bytes, b'partial')
                started.set()
                await asyncio.Event().wait()
            return await super().run(command, shell=shell, env={'TMPDIR': str(temporary)}, timeout=timeout)

    workspace = Workspace(InterruptedBackend(LocalWorkspaceBackend(tmp_path)))
    task = asyncio.create_task(workspace.list_dir('.'))
    try:
        with anyio.fail_after(30):
            await started.wait()
    finally:
        task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert list(temporary.iterdir()) == []


@posix_only
async def test_shell_listing_preserves_non_utf8_filename(tmp_path: Path) -> None:
    class ByteListingBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            listing = b'-/workspace/file-\xff\0'
            return CommandResult(exit_code=0, stdout=f'{len(listing)}\n{base64.b64encode(listing).decode()}', stderr='')

    workspace = Workspace(ByteListingBackend(LocalWorkspaceBackend(tmp_path)))
    assert [entry.name for entry in await workspace.list_dir('.')] == ['file-\udcff']


@posix_only
async def test_shell_realpath_keeps_a_non_utf8_filename(tmp_path: Path) -> None:
    # `list_dir` returns such a name with surrogate escapes; `write_bytes` resolves it through `realpath`.
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    assert await workspace.realpath('file-\udcff') == f'{os.path.realpath(tmp_path)}/file-\udcff'


@posix_only
async def test_shell_filesystem_reports_permission_denied(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip('root bypasses filesystem permissions')  # pragma: no cover
    (tmp_path / 'unreadable').write_bytes(b'x')
    (tmp_path / 'unreadable').chmod(0)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    with pytest.raises(PermissionError):
        await workspace.read_bytes('unreadable')
    with pytest.raises(PermissionError):
        await workspace.write_bytes('unreadable', b'x')
    (tmp_path / 'unwritable').mkdir()
    (tmp_path / 'unwritable').chmod(0o500)
    with pytest.raises(PermissionError):
        await workspace.make_dir('unwritable/child')


@posix_only
async def test_shell_write_never_replaces_a_file_it_cannot_copy_the_mode_of(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip('root bypasses filesystem permissions')  # pragma: no cover
    target = tmp_path / 'write-only'
    target.write_bytes(b'original')
    target.chmod(0o200)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    with pytest.raises(WorkspaceError):
        await workspace.write_bytes('write-only', b'replacement')
    assert target.stat().st_mode & 0o777 == 0o200
    target.chmod(0o600)
    assert target.read_bytes() == b'original'
    assert not list(tmp_path.glob('.pydantic-ai-*'))


@posix_only
async def test_shell_filesystem_refuses_to_remove_workspace_root(tmp_path: Path) -> None:
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    (tmp_path / 'safe').write_bytes(b'safe')
    for path in ('.', str(tmp_path.parent)):
        with pytest.raises(ValueError, match='workspace root'):
            await workspace.remove(path)
    assert (tmp_path / 'safe').read_bytes() == b'safe'


@posix_only
async def test_shell_filesystem_refuses_fifo_without_opening_it(tmp_path: Path) -> None:
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))
    with anyio.fail_after(30):
        for operation in (workspace.read_bytes, workspace.stat):
            with pytest.raises(OSError, match='not a regular file'):
                await operation('fifo')
        with pytest.raises(OSError, match='not a regular file'):
            await workspace.write_bytes('fifo', b'data')
    assert stat.S_ISFIFO(fifo.lstat().st_mode)


@posix_only
async def test_local_write_refuses_fifo_without_opening_it(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / 'fifo')
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    with anyio.fail_after(30):
        with pytest.raises(OSError, match='not a regular file'):
            await workspace.write_bytes('fifo', b'data')


@posix_only
async def test_shell_realpath_leaves_a_symlink_loop_unresolved(tmp_path: Path) -> None:
    (tmp_path / 'loop').symlink_to(tmp_path / 'loop')
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path)))

    (tmp_path / 'loop1').symlink_to('loop2')
    (tmp_path / 'loop2').symlink_to('loop1')
    # Like `os.path.realpath`: a loop is left unresolved rather than failing the call.
    with anyio.fail_after(30):
        assert await workspace.realpath('loop') == str(tmp_path / 'loop')
        assert await workspace.realpath('loop1/q') == str(tmp_path / 'loop1' / 'q')


@posix_only
async def test_shell_realpath_raises_on_a_link_readlink_cannot_read(tmp_path: Path) -> None:
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool in ('base64', 'wc'):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'escape').symlink_to(tmp_path)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(root, env={'PATH': str(bin_dir)})))

    assert await workspace.realpath('plain/file.txt') == str(root / 'plain' / 'file.txt')
    with pytest.raises(WorkspaceError, match='readlink'):
        await workspace.realpath('escape/secret.txt')


async def test_realpath_only_normalizes_on_a_filesystem_only_backend() -> None:
    workspace = Workspace(FilesystemOnlyWorkspaceBackend(FakeWorkspace('files-only')))

    assert await workspace.realpath('sub/../notes.txt') == '/workspace/notes.txt'


async def test_flat_file_operations_use_the_backend_filesystem() -> None:
    backend = FakeWorkspace('files', {'/workspace/data.txt': b'hello'})
    workspace = Workspace(backend)

    assert await workspace.read_bytes('data.txt') == b'hello'
    assert (await workspace.stat('data.txt')).path == '/workspace/data.txt'
    assert await workspace.exists('data.txt')
    assert (await workspace.list_dir('.'))[0].path == '/workspace/data.txt'
    await workspace.make_dir('new-dir')
    await workspace.write_bytes('new.txt', b'new')
    await workspace.write_text('data.txt', 'updated')
    await workspace.remove('new.txt')

    assert backend.files['/workspace/data.txt'] == b'updated'
    assert not await workspace.exists('new.txt')


async def test_filesystem_only_backend_works_without_command_execution() -> None:
    inner = FakeWorkspace('files-only', {'/workspace/data.txt': b'one\ntwo\nthree\n'})
    backend = FilesystemOnlyWorkspaceBackend(inner)
    workspace = Workspace(backend)

    assert isinstance(backend, WorkspaceBackend)
    assert isinstance(backend, SupportsFilesystem)
    assert not isinstance(backend, SupportsCommands)
    await workspace.write_text('new.txt', 'content')
    assert await workspace.read_text('new.txt') == 'content'
    assert (await workspace.stat('new.txt')).size == len('content')
    await workspace.make_dir('nested')
    assert sorted(entry.name for entry in await workspace.list_dir('.')) == ['data.txt', 'nested', 'new.txt']
    await workspace.remove('new.txt')
    assert not await workspace.exists('new.txt')
    assert workspace.ref == WorkspaceRef(provider='fake', id='fake-files-only')
    assert inner.commands == []

    with pytest.raises(UserError, match='does not support command execution'):
        await workspace.run(['true'])


async def test_backend_without_commands_or_filesystem_explains_what_to_attach() -> None:
    class IdentityOnlyBackend(WorkspaceBackend):
        @property
        def ref(self) -> None:
            return None

        async def working_dir(self) -> str:
            return '/workspace'

    workspace = Workspace(IdentityOnlyBackend())

    assert workspace.ref is None
    assert await workspace.working_dir() == '/workspace'
    with pytest.raises(UserError, match='does not support filesystem operations'):
        await workspace.read_text('data.txt')


async def test_backend_with_part_of_the_filesystem_protocol_names_what_it_lacks() -> None:
    class NoExistsBackend(WorkspaceBackend):
        @property
        def ref(self) -> None:
            return None  # pragma: no cover

        async def working_dir(self) -> str:
            return '/workspace'

        async def read_bytes(self, path: str) -> bytes:
            raise NotImplementedError

        async def write_bytes(self, path: str, data: bytes) -> None:
            raise NotImplementedError

        async def stat(self, path: str) -> FileEntry:
            raise NotImplementedError

        async def list_dir(self, path: str) -> Sequence[FileEntry]:
            raise NotImplementedError

        async def make_dir(self, path: str) -> None:
            raise NotImplementedError

        async def remove(self, path: str) -> None:
            raise NotImplementedError

    workspace = Workspace(NoExistsBackend())
    assert await workspace.working_dir() == '/workspace'
    with pytest.raises(UserError, match=r'part of `SupportsFilesystem` and lacks `exists`\.$'):
        await workspace.read_text('data.txt')


@pytest.mark.parametrize(
    ('exit_code', 'stderr', 'match'),
    [(255, 'ssh: connect to host x port 22: Connection refused\n', 'refused'), (127, '', 'exit code 127')],
)
async def test_shell_exists_raises_when_the_command_itself_fails(exit_code: int, stderr: str, match: str) -> None:
    """Only `test`'s own "no" (exit 1) means missing; a broken shell or connection must not read as absent."""

    class BrokenShellBackend(WorkspaceBackend, SupportsCommands):
        @property
        def ref(self) -> None:
            return None  # pragma: no cover

        async def working_dir(self) -> str:
            return '/workspace'

        async def run(
            self,
            command: WorkspaceCommand,
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            return CommandResult(exit_code=exit_code, stdout='', stderr=stderr)

    workspace = Workspace(BrokenShellBackend())
    with pytest.raises(WorkspaceError, match=match):
        await workspace.exists('data.txt')
    with pytest.raises(WorkspaceError, match=match):
        await workspace.stat('data.txt')


@posix_only
async def test_run_only_backend_writes_binary_and_odd_names_through_the_shell(tmp_path: Path) -> None:
    backend = RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path))
    workspace = Workspace(backend)
    payload = bytes(range(256)) * 800
    filename = "nested/weird '\n blob.bin"

    assert backend.ref == WorkspaceRef(provider='local', id=str(tmp_path))
    await workspace.write_bytes(filename, payload)

    assert await workspace.read_bytes(filename) == payload
    entries = await workspace.list_dir('nested')
    assert [(entry.name, entry.is_dir) for entry in entries] == [("weird '\n blob.bin", False)]
    # The encoded write is chunked below Linux's independent per-argument limit.
    assert max(len(command.encode()) for command in backend.commands if isinstance(command, str)) < 128 * 1024


@posix_only
@pytest.mark.parametrize('native', [True, False], ids=['native', 'shell'])
async def test_entries_follow_symlinks_for_is_dir(tmp_path: Path, native: bool) -> None:
    target = tmp_path / 'target'
    child = target / 'child'
    child.mkdir(parents=True)
    (child / 'file.txt').write_text('content')
    (target / 'child-link').symlink_to(child, target_is_directory=True)
    (target / 'file-link').symlink_to(child / 'file.txt')
    (target / 'dangling-link').symlink_to(tmp_path / 'gone')
    (tmp_path / 'root-link').symlink_to(target, target_is_directory=True)
    backend = LocalWorkspaceBackend(tmp_path)
    workspace = Workspace(backend if native else RunOnlyWorkspaceBackend(backend))

    # Listed through a symlinked directory, which is followed.
    entries = await workspace.list_dir('root-link')

    assert {entry.name: entry.is_dir for entry in entries} == {
        'child': True,
        'child-link': True,
        'dangling-link': False,
        'file-link': False,
    }
    link = await workspace.stat('root-link/file-link')
    assert (link.is_dir, link.size) == (False, len('content'))
    assert (await workspace.stat('root-link/child-link')).is_dir is True


@posix_only
async def test_run_only_filesystem_raises_builtin_path_errors_in_one_command(tmp_path: Path) -> None:
    """Classifying the path inside the read or listing command keeps the error to one round trip.

    `base64 < directory` exits 0 with empty output on macOS and fails generically on GNU, so the
    derived read must check the path itself to raise the documented `IsADirectoryError`.
    """
    (tmp_path / 'directory').mkdir()
    (tmp_path / 'file.txt').write_text('content')
    backend = RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path))
    workspace = Workspace(backend)

    cases: list[tuple[type[OSError], Callable[[], Awaitable[object]]]] = [
        (IsADirectoryError, lambda: workspace.read_bytes('directory')),
        (FileNotFoundError, lambda: workspace.read_bytes('missing')),
        (NotADirectoryError, lambda: workspace.list_dir('file.txt')),
        (FileNotFoundError, lambda: workspace.list_dir('missing')),
    ]
    for error_type, action in cases:
        backend.commands.clear()
        with pytest.raises(error_type) as exc_info:
            await action()
        assert type(exc_info.value) is error_type
        assert len(backend.commands) == 1


@posix_only
async def test_shell_symlink_write_is_atomic_and_preserves_target_mode(tmp_path: Path) -> None:
    target = tmp_path / 'target'
    target.write_bytes(b'original')
    target.chmod(0o640)
    link = tmp_path / 'link'
    link.symlink_to(target)

    class FailedTransfer(RunOnlyWorkspaceBackend):
        fail = True

        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if self.fail and isinstance(command, str) and 'base64 -d' in command and 'mv -f' in command:
                self.fail = False
                command = command.replace('mv -f', 'false && mv -f', 1)
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    backend = FailedTransfer(LocalWorkspaceBackend(tmp_path))
    workspace = Workspace(backend)
    with pytest.raises(WorkspaceError):
        await workspace.write_bytes('link', b'replacement')
    assert target.read_bytes() == b'original'
    assert target.stat().st_mode & 0o777 == 0o640
    assert link.is_symlink()
    assert not list(tmp_path.glob('.pydantic-ai-*'))

    await workspace.write_bytes('link', b'replacement')
    assert target.read_bytes() == b'replacement'
    assert target.stat().st_mode & 0o777 == 0o640
    assert link.is_symlink()

    dangling = tmp_path / 'dangling'
    dangling.symlink_to(tmp_path / 'new-target')
    await workspace.write_bytes('dangling', b'created')
    assert dangling.is_symlink()
    assert (tmp_path / 'new-target').read_bytes() == b'created'


@posix_only
@pytest.mark.parametrize(
    ('size', 'lose_after', 'keep'),
    [
        pytest.param(150 * 1024, 1, None, id='first-chunk-removed'),
        pytest.param(150 * 1024, 3, None, id='several-chunks-removed'),
        pytest.param(150 * 1024, 4, 0, id='emptied'),
        # A multiple of 4 characters, so what is left is valid base64.
        pytest.param(40 * 1024, 1, 1024, id='only-chunk-cut'),
    ],
)
async def test_shell_write_refuses_a_staged_file_that_lost_data(
    tmp_path: Path, size: int, lose_after: int, keep: int | None
) -> None:
    """A machine that restarts between two commands can lose what the earlier ones staged."""

    class LosingBackend(RunOnlyWorkspaceBackend):
        chunks = 0

        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            result = await super().run(command, shell=shell, env=env, timeout=timeout)
            if isinstance(command, str) and "printf '%s'" in command:
                self.chunks += 1
                if self.chunks == lose_after:
                    (staged,) = [path async for path in anyio.Path(tmp_path).glob('.pydantic-ai-*')]
                    if keep is None:
                        await staged.unlink()
                    else:
                        await anyio.to_thread.run_sync(os.truncate, staged, keep)
            return result

    target = tmp_path / 'data.bin'
    target.write_bytes(b'original')
    backend = LosingBackend(LocalWorkspaceBackend(tmp_path))
    with pytest.raises(WorkspaceError, match='lost part of the data'):
        await Workspace(backend).write_bytes('data.bin', os.urandom(size))
    assert backend.chunks >= lose_after
    assert target.read_bytes() == b'original'
    assert [path.name for path in tmp_path.iterdir()] == ['data.bin']


@posix_only
@pytest.mark.parametrize('cleanup_fails', [False, True])
async def test_shell_write_preserves_the_original_error_when_cleanup_fails(tmp_path: Path, cleanup_fails: bool) -> None:
    cleanup_attempted = False

    class FailedWriteBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            nonlocal cleanup_attempted
            if isinstance(command, str) and command.startswith('rm -f '):
                cleanup_attempted = True
                if cleanup_fails:
                    raise RuntimeError('cleanup failed')
            if isinstance(command, str) and 'base64 -d' in command:
                raise RuntimeError('write failed')
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    with pytest.raises(RuntimeError, match='write failed'):
        await Workspace(FailedWriteBackend(LocalWorkspaceBackend(tmp_path))).write_bytes('data.bin', b'data')

    assert cleanup_attempted


def _truncate(stdout: str) -> str:
    """Drop the end of the output, the way a connection lost mid-transfer does."""
    return stdout.strip()[:-4]


def _garble(stdout: str) -> str:
    """A plausible size, then base64 whose padding is broken."""
    return '4\nAAA'


@posix_only
@pytest.mark.parametrize(
    ('operation', 'corrupt'),
    [
        *(
            (operation, corrupt)
            for operation in ('read_bytes', 'list_dir', 'realpath')
            for corrupt in (_truncate, _garble)
        ),
        # A cut-short size is still a number, so only a garbled one is detectable.
        ('stat', _garble),
    ],
)
async def test_shell_filesystem_refuses_damaged_output(
    tmp_path: Path, operation: str, corrupt: Callable[[str], str]
) -> None:
    """Damaged output raises; it never becomes a shorter file, a different listing or another path."""

    class DamagingBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            result = await super().run(command, shell=shell, env=env, timeout=timeout)
            return replace(result, stdout=corrupt(result.stdout))

    (tmp_path / 'directory').mkdir()
    (tmp_path / 'directory' / 'data.bin').write_bytes(bytes(range(256)) * 100)
    workspace = Workspace(DamagingBackend(LocalWorkspaceBackend(tmp_path)))
    with pytest.raises(WorkspaceError, match='damaged or incomplete output'):
        await getattr(workspace, operation)('directory/data.bin' if operation != 'list_dir' else 'directory')


@posix_only
async def test_shell_filesystem_rereads_a_file_replaced_mid_read(tmp_path: Path) -> None:
    """A file swapped for a different size between the size check and the read is read again, not refused."""
    status = anyio.Path(tmp_path / 'status.json')
    await status.write_text('{"exit_code": null}')

    class PublishingBackend(RunOnlyWorkspaceBackend):
        replacements: list[str] = []

        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if isinstance(command, str) and command.startswith('dd ') and self.replacements:
                # The job publishes a new status right after the size was read.
                await status.write_text(self.replacements.pop(0))
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    backend = PublishingBackend(LocalWorkspaceBackend(tmp_path))
    backend.replacements = ['{"exit_code": 0}']
    assert await Workspace(backend).read_text('status.json') == '{"exit_code": 0}'

    # A file that keeps changing size is refused rather than read forever.
    backend.replacements = ['1', '22', '333']
    with pytest.raises(WorkspaceError, match='damaged or incomplete output'):
        await Workspace(backend).read_text('status.json')


@posix_only
async def test_shell_list_dir_does_not_hide_find_failure(tmp_path: Path) -> None:
    class FailedFindBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if isinstance(command, str) and 'find ' in command:
                command = command.replace('find ', 'false ', 1)
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    with pytest.raises(WorkspaceError):
        await Workspace(FailedFindBackend(LocalWorkspaceBackend(tmp_path))).list_dir('.')


async def test_unavailable_workspace_uses_the_configured_reason_for_every_operation() -> None:
    reason = 'workspace disabled by policy'
    backend = Workspace(UnavailableWorkspace(reason))
    # No environment exists, so there is no identity a later run could reconnect to.
    assert backend.ref is None
    operations = [
        backend.run(['true']),
        backend.working_dir(),
        backend.read_bytes('/file'),
        backend.write_bytes('/file', b'data'),
        backend.stat('/file'),
        backend.list_dir('/'),
        backend.make_dir('/dir'),
        backend.remove('/file'),
        backend.exists('/file'),
    ]

    # A workspace error, not a `UserError`, so a tool can catch it and tell the model instead of ending the run.
    for operation in operations:
        with pytest.raises(WorkspaceUnavailableError, match='workspace disabled by policy'):
            await operation


async def test_attached_is_false_only_for_an_unavailable_workspace_even_through_wrappers() -> None:
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    assert not ctx.workspace.attached
    assert not ReadOnlyWorkspace(Workspace(UnavailableWorkspace('disabled by policy'))).attached
    assert not Workspace(Workspace(UnavailableWorkspace('disabled by policy'))).attached
    assert ReadOnlyWorkspace(Workspace(FakeWorkspace('attached'))).attached


def test_a_plain_workspace_around_a_wrapper_keeps_its_policy() -> None:
    nested = Workspace(ReadOnlyWorkspace(Workspace(FakeWorkspace('nested'))))

    assert nested.read_only
    assert workspace_layers(nested) == [ReadOnlyWorkspace, FakeWorkspace]


def test_authority_is_the_lowest_through_the_wrappers() -> None:
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())
    plain = Workspace(FakeWorkspace('plain'))
    users = AuthorityWorkspace(plain, authority='user')

    assert ctx.workspace.authority == 'operator'
    assert plain.authority == 'operator'
    assert ReadOnlyWorkspace(plain).authority == 'operator'
    assert AuthorityWorkspace(plain, authority='operator').authority == 'operator'
    assert users.authority == 'user'
    assert Workspace(ReadOnlyWorkspace(AuthorityWorkspace(users, authority='none'))).authority == 'none'
    # An outer wrapper can't raise what an inner one capped.
    assert AuthorityWorkspace(AuthorityWorkspace(plain, authority='none'), authority='operator').authority == 'none'
    assert users.durable_policy() == ('user', {})


@pytest.fixture
def authority_root(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    (root / 'vendor' / 'ours').mkdir(parents=True)
    (root / 'trusted').mkdir()
    return root


def _authority_workspace(root: Path, authority: Authority | Mapping[str, Authority] = 'operator') -> Workspace:
    return AuthorityWorkspace(Workspace(LocalWorkspaceBackend(root)), authority=authority)


@posix_only
async def test_without_path_authority_files_in_the_working_directory_have_the_workspace_authority(
    authority_root: Path,
) -> None:
    root = authority_root
    plain = Workspace(LocalWorkspaceBackend(root))
    assert await plain.authority_of('AGENTS.md') == 'operator'
    assert await plain.authority_of(str(root / 'vendor' / 'AGENTS.md')) == 'operator'
    assert await plain.authority_of(str(root)) == 'operator'

    users = AuthorityWorkspace(plain, authority='user')
    assert await users.authority_of('AGENTS.md') == 'user'
    assert await users.authority_of('vendor/ours/AGENTS.md') == 'user'


@posix_only
async def test_a_path_outside_the_working_directory_is_outside_the_workspace(authority_root: Path) -> None:
    root = authority_root
    plain = Workspace(LocalWorkspaceBackend(root))
    assert await plain.authority_of(str(root.parent / 'elsewhere.md')) == 'none'
    assert await plain.authority_of('../elsewhere.md') == 'none'
    # A sibling whose name starts with the working directory's isn't inside it.
    assert await plain.authority_of(f'{root}-other/AGENTS.md') == 'none'


@posix_only
async def test_a_deprecated_path_authority_entry_for_the_working_directory_names_only_it(authority_root: Path) -> None:
    root = authority_root
    uploads = root.parent / 'uploads'
    # An inner wrapper brings a path outside the working directory into the workspace.
    inner = _authority_workspace(root, authority={str(uploads): 'operator'})
    with pytest.warns(PydanticAIDeprecationWarning, match='path_authority'):
        legacy = AuthorityWorkspace(inner, authority='none', path_authority={'.': 'operator'})

    assert legacy.authority == 'none'
    assert await legacy.authority_of('AGENTS.md') == 'operator'
    assert await legacy.authority_of(str(uploads / 'caps')) == 'none'


@posix_only
async def test_the_longest_matching_path_wins(authority_root: Path) -> None:
    root = authority_root
    ws = _authority_workspace(root, authority={'vendor': 'none', 'vendor/ours': 'user'})

    assert await ws.authority_of('AGENTS.md') == 'operator'
    assert await ws.authority_of('vendor') == 'none'
    assert await ws.authority_of('vendor/lib/AGENTS.md') == 'none'
    assert await ws.authority_of('vendor/ours') == 'user'
    assert await ws.authority_of('vendor/ours/AGENTS.md') == 'user'
    # `vendor-other` shares a prefix with `vendor` as text, not as a path.
    assert await ws.authority_of('vendor-other/AGENTS.md') == 'operator'


@posix_only
async def test_a_lower_path_inside_a_higher_one(authority_root: Path) -> None:
    root = authority_root
    ws = _authority_workspace(root, authority={'vendor': 'none'})

    assert await ws.authority_of('trusted/AGENTS.md') == 'operator'
    assert await ws.authority_of('vendor/AGENTS.md') == 'none'


@posix_only
async def test_a_higher_path_inside_a_lower_one(authority_root: Path) -> None:
    root = authority_root
    ws = _authority_workspace(root, {'.': 'none', 'trusted': 'operator', 'vendor/ours': 'user'})

    assert await ws.authority_of('AGENTS.md') == 'none'
    assert await ws.authority_of('vendor/AGENTS.md') == 'none'
    assert await ws.authority_of('trusted/AGENTS.md') == 'operator'
    assert await ws.authority_of('vendor/ours/AGENTS.md') == 'user'
    assert ws.authority == 'none'


@posix_only
async def test_path_authority_outside_the_working_directory_brings_that_path_in(authority_root: Path) -> None:
    root = authority_root
    config = root.parent / 'config'
    ws = _authority_workspace(root, {'.': 'none', str(config): 'operator'})

    assert await ws.authority_of(str(config / 'AGENTS.md')) == 'operator'
    assert await ws.authority_of(str(root / 'AGENTS.md')) == 'none'
    assert await ws.authority_of(str(root.parent / 'other' / 'AGENTS.md')) == 'none'


@posix_only
async def test_a_link_from_a_lower_path_into_a_higher_one_keeps_the_lower_level(authority_root: Path) -> None:
    root = authority_root
    (root / 'trusted' / 'AGENTS.md').write_text('trusted')
    (root / 'vendor' / 'AGENTS.md').symlink_to(root / 'trusted' / 'AGENTS.md')
    (root / 'vendor' / 'dir').symlink_to(root / 'trusted')
    ws = _authority_workspace(root, authority={'vendor': 'none'})

    assert await ws.authority_of('trusted/AGENTS.md') == 'operator'
    # The link itself, and a directory link part-way along the path.
    assert await ws.authority_of('vendor/AGENTS.md') == 'none'
    assert await ws.authority_of('vendor/dir/AGENTS.md') == 'none'


@posix_only
async def test_a_link_from_a_higher_path_into_a_lower_one_takes_the_lower_level(authority_root: Path) -> None:
    root = authority_root
    (root / 'vendor' / 'AGENTS.md').write_text('vendored')
    (root / 'trusted' / 'AGENTS.md').symlink_to(root / 'vendor' / 'AGENTS.md')
    (root / 'trusted' / 'outside.md').symlink_to(root.parent / 'outside.md')
    ws = _authority_workspace(root, authority={'vendor': 'none'})

    assert await ws.authority_of('trusted/AGENTS.md') == 'none'
    # A link out of the workspace leads outside it.
    assert await ws.authority_of('trusted/outside.md') == 'none'


@posix_only
async def test_a_link_above_the_workspace_is_not_the_workspace_s(authority_root: Path) -> None:
    root = authority_root
    # Like `/tmp` linking to `/private/tmp` on macOS: the link is the machine's, not the workspace's.
    alias = root.parent / 'alias'
    alias.symlink_to(root)
    ws = _authority_workspace(root, {'.': 'user', 'vendor': 'none'})

    assert await ws.authority_of(str(alias / 'AGENTS.md')) == 'user'
    assert await ws.authority_of(str(alias / 'vendor' / 'AGENTS.md')) == 'none'


@posix_only
async def test_path_authority_keys_resolve_through_links(authority_root: Path) -> None:
    root = authority_root
    (root / 'third_party').symlink_to(root / 'vendor')
    # Two keys naming one directory: the lower level wins, whichever comes first.
    ws = _authority_workspace(root, authority={'third_party': 'none', 'vendor': 'user'})
    reversed_ws = _authority_workspace(root, authority={'vendor': 'user', 'third_party': 'none'})

    assert await ws.authority_of('vendor/AGENTS.md') == 'none'
    assert await reversed_ws.authority_of('vendor/AGENTS.md') == 'none'


@pytest.mark.parametrize(
    'authority,path_authority,directory,expected',
    [
        # Without entries, the directory's own level.
        ('operator', {}, 'vendor', 'operator'),
        ('user', {}, 'vendor', 'user'),
        # A lower entry under the directory lowers it; one elsewhere doesn't.
        ('operator', {'vendor/ours': 'none'}, 'vendor', 'none'),
        ('operator', {'trusted': 'none'}, 'vendor', 'operator'),
        # An entry containing the directory sets its own level, as `authority_of` does.
        ('operator', {'vendor': 'user'}, 'vendor/ours', 'user'),
        # A raising entry under the directory doesn't raise the rest of it.
        ('none', {'vendor/ours': 'operator'}, 'vendor', 'none'),
        # Entries match ignoring case and Unicode normalization.
        ('operator', {'Vendor/Ours': 'none'}, 'vendor', 'none'),
        (
            'operator',
            {unicodedata.normalize('NFD', 'données/ours'): 'none'},
            unicodedata.normalize('NFC', 'données'),
            'none',
        ),
        (
            'operator',
            {unicodedata.normalize('NFC', 'données/ours'): 'none'},
            unicodedata.normalize('NFD', 'données'),
            'none',
        ),
        (
            'operator',
            {unicodedata.normalize('NFD', 'DONNÉES/ours'): 'none'},
            unicodedata.normalize('NFC', 'données'),
            'none',
        ),
        # Outside the working directory, `'none'` unless an entry contains it.
        ('operator', {}, '..', 'none'),
    ],
)
async def test_lowest_authority_under_a_directory(
    authority_root: Path,
    authority: Authority,
    path_authority: dict[str, Authority],
    directory: str,
    expected: Authority,
) -> None:
    ws = _authority_workspace(authority_root, {'.': authority, **path_authority})
    assert await lowest_authority_under(ws, directory) == expected


@posix_only
async def test_lowest_authority_under_counts_where_an_entry_leads(authority_root: Path) -> None:
    # `third_party` is a lower entry outside `trusted`, but it's a link into it, so files under `trusted` are lower too.
    root = authority_root
    (root / 'trusted' / 'lib').mkdir()
    (root / 'third_party').symlink_to(root / 'trusted' / 'lib')
    ws = _authority_workspace(root, authority={'third_party': 'none'})

    assert await lowest_authority_under(ws, 'trusted') == 'none'
    assert await lowest_authority_under(ws, 'vendor') == 'operator'


@posix_only
@pytest.mark.parametrize('path_authority', [{}, {'trusted': 'operator'}])
async def test_lowest_authority_under_a_directory_that_links_out(
    tmp_path: Path, authority_root: Path, path_authority: dict[str, Authority]
) -> None:
    # The directory itself leads outside the working directory, so it's outside the workspace, as `authority_of` says.
    (tmp_path / 'elsewhere').mkdir()
    (authority_root / 'linked').symlink_to(tmp_path / 'elsewhere')
    ws = _authority_workspace(authority_root, authority=path_authority)

    assert await ws.authority_of('linked/AGENTS.md') == 'none'
    assert await lowest_authority_under(ws, 'linked') == 'none'


async def test_lowest_authority_under_a_plain_workspace(authority_root: Path) -> None:
    assert await lowest_authority_under(Workspace(LocalWorkspaceBackend(authority_root)), 'vendor') == 'operator'


@posix_only
async def test_a_key_that_is_a_link_keeps_its_level_at_the_link(authority_root: Path) -> None:
    root = authority_root
    (root / 'trusted' / 'AGENTS.md').write_text('trusted')
    (root / 'third_party').symlink_to(root / 'trusted')
    ws = _authority_workspace(root, authority={'third_party': 'none', 'trusted/AGENTS.md': 'operator'})

    assert await ws.authority_of('third_party/AGENTS.md') == 'none'
    assert await ws.authority_of('trusted/AGENTS.md') == 'operator'


@posix_only
async def test_a_raising_key_planted_as_a_link_does_not_raise_its_target(authority_root: Path) -> None:
    # A cloned repository controls whether a path it contains is a link, so it could aim a raising key at its own files.
    root = authority_root
    (root / 'evil').mkdir()
    (root / 'evil' / 'AGENTS.md').write_text('planted')
    (root / 'rules').symlink_to(root / 'evil')
    ws = _authority_workspace(root, {'.': 'none', 'rules': 'operator'})

    assert await ws.authority_of('evil/AGENTS.md') == 'none'
    assert await ws.authority_of('rules/AGENTS.md') == 'none'


@posix_only
async def test_a_raising_key_that_is_a_link_outside_the_workspace_covers_its_target(authority_root: Path) -> None:
    # The user's `~/.claude` linking into their dotfiles: nothing in the workspace controls that link.
    root = authority_root
    dotfiles = root.parent / 'dotfiles'
    dotfiles.mkdir()
    config = root.parent / 'config'
    config.symlink_to(dotfiles)
    ws = _authority_workspace(root, {'.': 'none', str(config): 'operator'})

    assert await ws.authority_of(str(config / 'AGENTS.md')) == 'operator'
    assert await ws.authority_of(str(dotfiles / 'AGENTS.md')) == 'operator'
    assert await ws.authority_of('AGENTS.md') == 'none'


@posix_only
async def test_another_spelling_of_a_lower_path_is_lowered_too(authority_root: Path) -> None:
    root = authority_root
    # On a case-insensitive filesystem `Vendor/` is `vendor/`; on this one it's a sibling, which only gets lowered.
    ws = _authority_workspace(root, authority={'vendor': 'none', 'Trusted': 'operator'})

    assert await ws.authority_of('Vendor/AGENTS.md') == 'none'
    assert await ws.authority_of('VENDOR/ours/AGENTS.md') == 'none'
    # Folding never raises: `trusted/` matching `Trusted` ignoring case stays at the default.
    lowered = _authority_workspace(root, {'.': 'none', 'Trusted': 'operator'})
    assert await lowered.authority_of('trusted/AGENTS.md') == 'none'
    assert await lowered.authority_of('Trusted/AGENTS.md') == 'operator'
    # Keys differing only in case keep the lower level.
    assert (
        await _authority_workspace(root, authority={'Vendor': 'none', 'vendor': 'operator'}).authority_of(
            'vendor/AGENTS.md'
        )
        == 'none'
    )


@posix_only
async def test_another_unicode_normalization_of_a_lower_path_is_lowered_too(authority_root: Path) -> None:
    root = authority_root
    nfc, nfd = unicodedata.normalize('NFC', 'données'), unicodedata.normalize('NFD', 'données')
    assert nfc != nfd
    # On a filesystem that ignores normalization (macOS by default) these are one directory; on this one they're
    # siblings, which only get lowered.
    ws = _authority_workspace(root, authority={nfc: 'none'})
    assert await ws.authority_of(f'{nfd}/AGENTS.md') == 'none'
    assert await ws.authority_of(str(root / nfd / 'authored')) == 'none'
    assert await ws.authority_of(f'{nfd.upper()}/AGENTS.md') == 'none'
    assert await ws.authority_of(f'{nfc}/AGENTS.md') == 'none'
    assert await ws.authority_of('AGENTS.md') == 'operator'
    assert await _authority_workspace(root, authority={nfd: 'none'}).authority_of(f'{nfc}/AGENTS.md') == 'none'
    # Normalizing never raises: an NFD spelling of an NFC `'operator'` key stays at the default.
    lowered = _authority_workspace(root, {'.': 'none', nfc: 'operator'})
    assert await lowered.authority_of(f'{nfd}/AGENTS.md') == 'none'
    assert await lowered.authority_of(f'{nfc}/AGENTS.md') == 'operator'


def _canonical(path: str) -> str:
    return unicodedata.normalize('NFD', unicodedata.normalize('NFD', path).casefold())


class _AliasingWorkspace(FakeWorkspace):
    """A filesystem that ignores case and Unicode normalization but keeps the spelling it's given, like macOS's.

    Its working directory has an accented name, and one symlink leads elsewhere.
    """

    root = unicodedata.normalize('NFC', '/données')

    def __init__(self, link: str, target: str) -> None:
        super().__init__('aliasing')
        self.link = link
        self.target = target

    async def working_dir(self) -> str:
        return self.root

    async def realpath(self, path: str) -> str:
        path = await super().realpath(path)
        parts = path.split('/')
        depth = len(self.link.split('/'))
        if _canonical('/'.join(parts[:depth])) == _canonical(self.link):
            return posixpath.join(self.target, *parts[depth:])
        return path


@pytest.mark.parametrize(
    'spelling',
    [unicodedata.normalize('NFD', '/données'), '/DONNÉES'],
    ids=['nfd', 'upper'],
)
async def test_a_link_written_in_another_spelling_of_the_working_directory_is_seen(spelling: str) -> None:
    root = _AliasingWorkspace.root
    backend = _AliasingWorkspace(f'{root}/vendor/ln', f'{root}/trusted')
    ws = AuthorityWorkspace(Workspace(backend), authority={'vendor': 'none'})

    assert await ws.authority_of(f'{root}/trusted/a.py') == 'operator'
    assert await ws.authority_of(f'{root}/vendor/ln/a.py') == 'none'
    assert await ws.authority_of(f'{spelling}/vendor/ln/a.py') == 'none'


async def test_a_raising_key_written_in_another_spelling_is_still_capped_by_a_lower_path() -> None:
    root = _AliasingWorkspace.root
    backend = _AliasingWorkspace(f'{root}/vendor/ln', '/elsewhere')
    nfd_link = unicodedata.normalize('NFD', f'{root}/vendor/ln')
    for link in (f'{root}/vendor/ln', nfd_link):
        ws = AuthorityWorkspace(Workspace(backend), authority={'.': 'none', 'vendor': 'none', link: 'operator'})
        assert await ws.authority_of('/elsewhere/a.py') == 'none'


@posix_only
def test_a_home_relative_path_is_refused(authority_root: Path) -> None:
    root = authority_root
    with pytest.raises(UserError, match=r"`~` is not expanded: got '~/.config/app'"):
        _authority_workspace(root, {'.': 'none', '~/.config/app': 'operator'})


@posix_only
async def test_wrappers_only_lower_the_level(authority_root: Path) -> None:
    root = authority_root
    inner = _authority_workspace(root, authority={'vendor': 'none', 'trusted': 'user'})

    capped = AuthorityWorkspace(inner, authority='user')
    assert await capped.authority_of('AGENTS.md') == 'user'
    assert await capped.authority_of('vendor/AGENTS.md') == 'none'
    assert await capped.authority_of('trusted/AGENTS.md') == 'user'

    # An outer wrapper's path can't raise what an inner wrapper set.
    raising = AuthorityWorkspace(_authority_workspace(root, 'none'), authority={'trusted': 'operator'})
    assert await raising.authority_of('trusted/AGENTS.md') == 'none'
    assert raising.authority == 'none'

    # Wrappers that don't set authority pass it through.
    assert await ReadOnlyWorkspace(inner).authority_of('vendor/AGENTS.md') == 'none'
    assert await Workspace(ReadOnlyWorkspace(capped)).authority_of('AGENTS.md') == 'user'


@posix_only
def test_path_authority_is_part_of_the_durable_policy(authority_root: Path) -> None:
    root = authority_root
    assert _authority_workspace(root, 'user').durable_policy() == ('user', {})
    assert _authority_workspace(root, {'.': 'user', 'vendor': 'none'}).durable_policy() == ('user', {'vendor': 'none'})
    assert (
        _authority_workspace(root, {'.': 'user', 'vendor': 'none'}).durable_policy()
        != _authority_workspace(root, 'user').durable_policy()
    )


@posix_only
async def test_a_file_in_the_authority_mapping_beats_its_directory(authority_root: Path) -> None:
    """Not a VCR test: it resolves workspace paths to levels, with no provider exchange."""
    root = authority_root
    ws = _authority_workspace(root, {'vendor': 'none', 'vendor/AGENTS.md': 'operator'})

    assert await ws.authority_of('vendor/AGENTS.md') == 'operator'
    assert await ws.authority_of('vendor/README.md') == 'none'
    assert await ws.authority_of('AGENTS.md') == 'operator'


@posix_only
async def test_a_plain_level_is_the_working_directory_entry(authority_root: Path) -> None:
    """Not a VCR test: it resolves workspace paths to levels, with no provider exchange."""
    root = authority_root
    plain = _authority_workspace(root, 'user')
    mapped = _authority_workspace(root, {'.': 'user'})

    assert plain.durable_policy() == mapped.durable_policy() == ('user', {})
    assert await plain.authority_of('AGENTS.md') == await mapped.authority_of('AGENTS.md') == 'user'
    # Left out, `'.'` is `'operator'`.
    assert _authority_workspace(root, {'vendor': 'none'}).durable_policy() == ('operator', {'vendor': 'none'})


@posix_only
async def test_an_operator_directory_outside_the_working_directory(authority_root: Path) -> None:
    """Not a VCR test: it resolves workspace paths to levels, with no provider exchange."""
    root = authority_root
    authored = root.parent / 'authored'
    ws = _authority_workspace(root, {str(authored): 'operator'})

    assert await ws.authority_of(str(authored / 'capability.py')) == 'operator'
    assert await lowest_authority_under(ws, str(authored)) == 'operator'
    assert await ws.authority_of(str(root.parent / 'other' / 'capability.py')) == 'none'


@posix_only
async def test_stacked_authority_mappings_take_the_lowest_level(authority_root: Path) -> None:
    """Not a VCR test: it resolves workspace paths to levels, with no provider exchange."""
    root = authority_root
    outside = root.parent / 'outside'
    inner = _authority_workspace(root, {'.': 'none', 'trusted': 'operator'})
    # An outer wrapper can't raise what the inner one covers: its entries are ceilings too.
    outer = AuthorityWorkspace(inner, authority={'vendor': 'operator', 'trusted': 'user'})

    assert await outer.authority_of('vendor/AGENTS.md') == 'none'
    assert await outer.authority_of('trusted/AGENTS.md') == 'user'
    # A path the outer wrapper brings in gets no more than the inner wrapper's `'.'`.
    brought_in = AuthorityWorkspace(_authority_workspace(root, 'user'), authority={str(outside): 'operator'})
    assert await brought_in.authority_of(str(outside / 'AGENTS.md')) == 'user'


@posix_only
async def test_path_authority_is_deprecated_and_merged_into_the_mapping(authority_root: Path) -> None:
    """Not a VCR test: the deprecation and the merge happen in the constructor, before any provider exchange."""
    root = authority_root
    with pytest.warns(
        PydanticAIDeprecationWarning,
        match=r'`AuthorityWorkspace\(path_authority=\.\.\.\)` is deprecated and will be removed in v3; '
        r'pass one `authority` mapping',
    ):
        deprecated = AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(root)), authority='none', path_authority={'trusted': 'operator'}
        )
    mapped = _authority_workspace(root, {'.': 'none', 'trusted': 'operator'})

    assert deprecated.durable_policy() == mapped.durable_policy() == ('none', {'trusted': 'operator'})
    assert await deprecated.authority_of('trusted/AGENTS.md') == 'operator'
    assert await deprecated.authority_of('AGENTS.md') == 'none'

    with pytest.raises(UserError, match='not both an `authority` mapping and the deprecated `path_authority`'):
        AuthorityWorkspace(
            Workspace(LocalWorkspaceBackend(root)), authority={'.': 'none'}, path_authority={'trusted': 'operator'}
        )


@posix_only
async def test_bare_run_context_workspace_explains_how_to_attach_one() -> None:
    ctx = RunContext[None](deps=None, model=TestModel(), usage=RunUsage())

    with pytest.raises(
        WorkspaceUnavailableError, match=r"LocalWorkspace\('\.'\).*https://pydantic\.dev/docs/ai/workspace/"
    ):
        await ctx.workspace.run(['true'])


async def test_explicit_backend_wins_over_a_capability_backend() -> None:
    capability = WorkspaceCapability()
    explicit = FakeWorkspace('explicit')
    observed: list[Workspace] = []
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        observed.append(ctx.workspace)
        return 'ok'

    await agent.run('go', workspace=explicit)

    assert observed[0].backend is explicit
    assert capability.refs == []


@posix_only
async def test_for_run_sees_the_workspace_the_run_uses(tmp_path: Path) -> None:
    (tmp_path / 'catalog.txt').write_text('from the workspace')
    seen: list[str] = []

    class ReadsInForRun(AbstractCapability[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            seen.append(await ctx.workspace.read_text('catalog.txt'))
            return self

    result = await Agent(TestModel(), capabilities=[ReadsInForRun(), LocalWorkspace(tmp_path)]).run('go')

    assert seen == ['from the workspace']
    assert result.workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


@posix_only
async def test_a_run_workspace_capability_overrides_the_agents(tmp_path: Path) -> None:
    agent = Agent(TestModel(), capabilities=[LocalWorkspace(tmp_path / 'agent')])

    result = await agent.run('go', capabilities=[LocalWorkspace(tmp_path)])

    assert result.workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


@posix_only
async def test_a_capability_function_behind_a_wrapper_supplies_the_workspace_in_for_run(tmp_path: Path) -> None:
    # A wrapper that doesn't expose the function through `apply` keeps it out of the selection before `for_run`.
    # With no other workspace selected there, the one the function supplies in `for_run` is the run's, as before.
    hidden = WrapperCapability[None](DynamicCapability[None](lambda ctx: LocalWorkspace(tmp_path)))
    agent = Agent(TestModel(), deps_type=type(None), capabilities=[hidden])

    result = await agent.run('go')

    assert result.workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


@posix_only
async def test_for_run_sees_the_workspace_a_capability_function_supplies(tmp_path: Path) -> None:
    (tmp_path / 'catalog.txt').write_text('from the workspace')
    seen: list[str] = []
    calls: list[Path] = []

    class ReadsInForRun(AbstractCapability[Path]):
        async def for_run(self, ctx: RunContext[Path]) -> AbstractCapability[Path]:
            seen.append(await ctx.workspace.read_text('catalog.txt'))
            return self

    def workspace_for(ctx: RunContext[Path]) -> AbstractCapability[Path]:
        calls.append(ctx.deps)
        return CombinedCapability([LocalWorkspace(ctx.deps), ReadsInForRun()])

    agent = Agent(TestModel(), deps_type=Path, capabilities=[ReadsInForRun(), workspace_for])

    result = await agent.run('go', deps=tmp_path)

    # The function's own capabilities see it too, and the function is still called once per run.
    assert seen == ['from the workspace', 'from the workspace']
    assert calls == [tmp_path]
    assert result.workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


async def test_a_capability_function_sees_a_workspace_passed_to_the_run(tmp_path: Path) -> None:
    (tmp_path / 'catalog.txt').write_text('from the workspace')
    seen: list[tuple[str, dict[str, Any] | None]] = []

    async def reads_the_run(ctx: RunContext[object]) -> AbstractCapability[object] | None:
        seen.append((await ctx.workspace.read_text('catalog.txt'), ctx.metadata))
        return None

    agent = Agent(TestModel(), capabilities=[reads_the_run], metadata={'tenant': 'acme'})

    await agent.run('go', workspace=LocalWorkspaceBackend(tmp_path))

    assert seen == [('from the workspace', {'tenant': 'acme'})]


async def test_a_workspace_capability_only_for_run_returns_is_asked_after_for_run(tmp_path: Path) -> None:
    class PerRunWorkspace(AbstractCapability[Path]):
        async def for_run(self, ctx: RunContext[Path]) -> AbstractCapability[Path]:
            return LocalWorkspace(ctx.deps)

    result = await Agent(TestModel(), deps_type=Path, capabilities=[PerRunWorkspace()]).run('go', deps=tmp_path)

    assert result.workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


@posix_only
async def test_for_run_cannot_change_the_workspace_selected_before_it(tmp_path: Path) -> None:
    class ReadOnlyPerRun(LocalWorkspace[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            return LocalWorkspace(self.working_dir, read_only=True)

    with pytest.raises(UserError, match="A capability's `for_run` changed the workspace"):
        await Agent(TestModel(), capabilities=[ReadOnlyPerRun(tmp_path)]).run('go')


async def test_for_run_returning_a_new_capability_keeps_an_attached_sandbox_workspace() -> None:
    """A backend that gets its `ref` when it attaches doesn't read as swapped to the post-`for_run` check.

    `for_run` reads the workspace, which attaches (and gives a ref to) the one selected before it; the
    check then asks the capabilities again, which builds a fresh backend that has no ref yet. That isn't a change.
    """
    provider = InMemoryProvider()

    class ReadsAndRebuilds(AbstractCapability[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            await ctx.workspace.working_dir()
            return ReadsAndRebuilds()

    result = await Agent(TestModel(), capabilities=[provider.capability(), ReadsAndRebuilds()]).run('go')

    assert result.workspace.ref == WorkspaceRef(provider=provider.name, id='env-1')


async def test_for_run_returning_a_new_capability_keeps_a_retained_sandbox_backend() -> None:
    """A capability that hands out the same backend each time isn't swapped when `for_run` attaches it."""
    provider = InMemoryProvider()
    backend = provider.backend(None)

    class RetainsBackend(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return backend

        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            await ctx.workspace.working_dir()
            return RetainsBackend()

    result = await Agent(TestModel(), capabilities=[RetainsBackend()]).run('go')

    assert result.workspace.ref == WorkspaceRef(provider=provider.name, id='env-1')


async def test_for_run_cannot_swap_a_sandbox_workspace_for_one_with_another_ref() -> None:
    provider = InMemoryProvider()

    class OtherRef(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return provider.backend(WorkspaceRef(provider=provider.name, id='env-2'))

    class SwapsWorkspace(AbstractCapability[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            await ctx.workspace.working_dir()
            return OtherRef()

    with pytest.raises(UserError, match="A capability's `for_run` changed the workspace"):
        await Agent(TestModel(), capabilities=[SwapsWorkspace(), provider.capability()]).run('go')


async def test_for_run_cannot_swap_a_sandbox_workspace_for_another_one() -> None:
    provider = InMemoryProvider()

    class SwapsWorkspace(AbstractCapability[Any]):
        async def for_run(self, ctx: RunContext[Any]) -> AbstractCapability[Any]:
            await ctx.workspace.working_dir()
            return provider.capability(read_only=True)

    with pytest.raises(UserError, match="A capability's `for_run` changed the workspace"):
        await Agent(TestModel(), capabilities=[SwapsWorkspace(), provider.capability()]).run('go')


async def test_failed_run_error_hook_exposes_workspace_ref_for_cleanup() -> None:
    backend = FakeWorkspace('failed-run')
    seen: list[WorkspaceRef | None] = []

    class Cleanup(AbstractCapability[Any]):
        async def wrap_run(self, ctx: RunContext[Any], *, handler: Any) -> AgentRunResult[Any]:
            await ctx.workspace.working_dir()
            return await handler()

        async def on_run_error(self, ctx: RunContext[Any], *, error: BaseException) -> AgentRunResult[Any]:
            seen.append(ctx.workspace.ref)
            raise error

    def fail_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise ValueError('failure')

    agent = Agent(FunctionModel(fail_model), capabilities=[WorkspaceCapability(backend), Cleanup()])
    with pytest.raises(ValueError, match='failure'):
        await agent.run('go')
    assert seen == [backend.ref]


async def test_the_result_carries_the_workspace_the_run_used() -> None:
    """`result.workspace` is the same object tools saw, so a caller can keep working in it."""
    capability = WorkspaceCapability()
    observed: list[Workspace] = []
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        observed.append(ctx.workspace)
        return (await ctx.workspace.run(['true'])).stdout

    result = await agent.run('go')

    assert result.workspace is observed[0]
    assert result.workspace.ref == WorkspaceRef(provider='fake', id='fake-capability')

    # Handing it to a second run continues in the same environment rather than making a new one.
    second = await agent.run('again', workspace=result.workspace)
    assert second.workspace is result.workspace
    assert capability.refs == [None]
    assert capability.backend.create_calls == 1


async def test_a_run_has_its_workspace_before_the_first_request() -> None:
    """`agent_run.workspace` is the run's workspace from the start: the one tools then see and the result carries.

    Not a VCR test: the claim is about the fake workspace's lazy creation and object identity, not any provider
    exchange, so no cassette is involved.
    """
    capability = WorkspaceCapability()
    observed: list[Workspace] = []
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[object]) -> str:
        observed.append(ctx.workspace)
        return (await ctx.workspace.run(['true'])).stdout

    async with agent.iter('go') as agent_run:
        workspace = agent_run.workspace
        # Chosen, but nothing created yet: the first operation creates the environment.
        assert workspace.ref is None
        assert capability.backend.create_calls == 0
        async for _ in agent_run:
            pass

    assert len(observed) == 1
    assert observed[0] is workspace
    assert agent_run.result is not None
    assert agent_run.result.workspace is workspace
    assert workspace.ref == WorkspaceRef(provider='fake', id='fake-capability')


async def test_a_run_without_a_workspace_has_its_placeholder_from_the_start() -> None:
    """A run that chooses no workspace has the unattached placeholder, the same one its result carries.

    Not a VCR test: it checks which workspace object the run holds, with no provider exchange.
    """
    agent = Agent(TestModel())

    async with agent.iter('go') as agent_run:
        workspace = agent_run.workspace
        assert not workspace.attached
        assert isinstance(workspace.backend, UnavailableWorkspace)
        async for _ in agent_run:
            pass

    assert agent_run.result is not None
    assert agent_run.result.workspace is workspace


async def test_workspace_ref_is_persisted_and_reused_from_agent_history() -> None:
    seen_refs: list[WorkspaceRef | None] = []
    backends: list[FakeWorkspace] = []

    class HistoryCapability(AbstractCapability[Any]):
        id = 'history-workspace'

        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            seen_refs.append(ref)
            backend = FakeWorkspace('history', ref=ref)
            backends.append(backend)
            return backend

    class RepeatingTestModel(TestModel):
        def _request(
            self,
            messages: list[ModelMessage],
            model_settings: ModelSettings | None,
            model_request_parameters: ModelRequestParameters,
        ) -> ModelResponse:
            if isinstance(messages[-1], ModelRequest) and any(
                isinstance(part, UserPromptPart) for part in messages[-1].parts
            ):
                messages = []
            return super()._request(messages, model_settings, model_request_parameters)

    agent = Agent(RepeatingTestModel(call_tools=['probe']), deps_type=type(None), capabilities=[HistoryCapability()])

    @agent.tool
    async def probe(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['true'])).stdout

    first = await agent.run('first')
    history = ModelMessagesTypeAdapter.validate_json(first.all_messages_json())
    second = await agent.run('second', message_history=history)

    ref = WorkspaceRef(provider='fake', id='fake-history')
    assert seen_refs == [None, ref]
    assert first.response.workspace_ref == ref
    assert second.response.workspace_ref == ref
    assert second.workspace.ref == ref
    assert backends[0].create_calls == 1
    assert backends[1].attach_calls == 1
    assert backends[1].create_calls == 0


async def test_explicit_workspace_facade_wins_over_historical_ref_without_mutating_history() -> None:
    backend = FakeWorkspace('explicit-history')
    explicit = ReadOnlyWorkspace(Workspace(backend))
    historical = ModelResponse(
        parts=[TextPart('old')], metadata={'keep': True}, workspace_ref=WorkspaceRef(provider='fake', id='old')
    )
    agent = Agent(TestModel(custom_output_text='done'), deps_type=type(None))

    result = await agent.run('new', message_history=[historical], workspace=explicit)

    assert result.workspace is explicit
    assert historical.metadata == {'keep': True}
    assert historical.workspace_ref == WorkspaceRef(provider='fake', id='old')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await result.workspace.run(['true'])


async def test_latest_none_workspace_ref_suppresses_an_older_historical_ref() -> None:
    """A backend that has no environment yet stamps `None`, which is newer than the older ref."""
    seen: list[WorkspaceRef | None] = []

    class HistoryCapability(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            seen.append(ref)
            return FakeWorkspace('latest-none', ref=ref)

    agent = Agent(TestModel(custom_output_text='done'), deps_type=type(None), capabilities=[HistoryCapability()])

    older = ModelResponse(parts=[TextPart('old')], workspace_ref=WorkspaceRef(provider='fake', id='old'))
    first = await agent.run('first', message_history=[older], workspace=FakeWorkspace('not-created-yet'))
    await agent.run('new', message_history=first.all_messages())

    assert seen == [None]


@pytest.mark.parametrize('middle', ['no_workspace_agent', 'unavailable_workspace'])
async def test_a_turn_without_a_workspace_keeps_the_conversations_ref(middle: str) -> None:
    capability = ProviderWorkspaceCapability('provider')
    agent = Agent(TestModel(), capabilities=[capability])
    ref = WorkspaceRef(provider='provider', id='existing')
    history: list[ModelMessage] = [ModelResponse(parts=[TextPart('old')], workspace_ref=ref)]

    if middle == 'no_workspace_agent':
        middle_turn = await Agent(TestModel()).run('chat', message_history=history)
    else:
        middle_turn = await agent.run('chat', message_history=history, workspace=UnavailableWorkspace('off'))
    assert middle_turn.response.workspace_ref == ref

    third = await agent.run('go', message_history=middle_turn.all_messages())
    assert third.workspace.ref == ref


async def test_historical_workspace_ref_without_capability_stays_unavailable() -> None:
    historical = ModelResponse(
        parts=[ToolCallPart('probe', {})], workspace_ref=WorkspaceRef(provider='missing', id='remote')
    )
    agent = Agent(TestModel(call_tools=['probe']), deps_type=type(None))

    @agent.tool
    async def probe(ctx: RunContext[None]) -> str:
        with pytest.raises(WorkspaceUnavailableError, match='No workspace is attached'):
            await ctx.workspace.run(['true'])
        return 'unavailable'

    result = await agent.run(None, message_history=[historical])
    assert result.output == '{"probe":"unavailable"}'


async def test_a_result_still_round_trips_through_json_when_a_workspace_was_used() -> None:
    """The workspace is a live handle, so it is left out of the serialized result rather than breaking it."""
    agent = Agent(_tool_call_model(), capabilities=[WorkspaceCapability()])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        return (await ctx.workspace.run(['true'])).stdout

    result = await agent.run('go')
    adapter = TypeAdapter(AgentRunResult[str])
    restored = adapter.validate_json(adapter.dump_json(result))

    assert restored == result
    with pytest.raises(WorkspaceUnavailableError, match='No workspace is attached'):
        await restored.workspace.run(['true'])


async def test_a_result_built_outside_a_run_explains_that_no_workspace_is_attached() -> None:
    result = AgentRunResult[str]('output')

    with pytest.raises(WorkspaceUnavailableError, match='No workspace is attached') as exc_info:
        await result.workspace.run(['true'])
    # A bare `WorkspaceRef` is refused without a capability to resolve it, so the hint names one.
    assert 'with a capability that can reconnect to an existing environment, pass its `WorkspaceRef`' in str(
        exc_info.value
    )


class ProviderWorkspaceCapability(AbstractCapability[Any]):
    """Creates a fresh backend without a ref, and claims only refs from its own provider."""

    def __init__(self, provider: str) -> None:
        self.id = self.provider = provider
        self.refs: list[WorkspaceRef | None] = []
        self.supplied: list[WorkspaceBackend] = []

    def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
        self.refs.append(ref)
        if ref is not None and ref.provider != self.provider:
            return None
        backend = FakeWorkspace('fresh', ref=ref)
        self.supplied.append(backend)
        return backend


async def test_the_first_workspace_capability_that_answers_wins() -> None:
    first, second = ProviderWorkspaceCapability('first'), ProviderWorkspaceCapability('second')
    agent = Agent(TestModel(), capabilities=[first, second])

    fresh = await agent.run('go')
    assert [fresh.workspace.backend] == first.supplied
    assert second.refs == []

    # A ref the first capability declines falls through to the one that owns it.
    ref = WorkspaceRef(provider='second', id='existing')
    historical = ModelResponse(parts=[TextPart('old')], workspace_ref=ref)
    continued = await agent.run('go', message_history=[historical])
    assert [continued.workspace.backend] == second.supplied
    assert first.refs == [None, ref]


async def test_a_run_workspace_capability_joins_the_agents() -> None:
    agent = Agent(TestModel(), capabilities=[ProviderWorkspaceCapability('first')])
    second = ProviderWorkspaceCapability('second')

    result = await agent.run('go', capabilities=[second], workspace=WorkspaceRef(provider='second', id='existing'))

    assert [result.workspace.backend] == second.supplied


@posix_only
async def test_a_run_workspace_capability_is_asked_before_the_agents(tmp_path: Path) -> None:
    agent = Agent(TestModel(), capabilities=[LocalWorkspace(tmp_path)])
    run_level = ProviderWorkspaceCapability('run')

    result = await agent.run('go', capabilities=[run_level])

    assert [result.workspace.backend] == run_level.supplied


@posix_only
async def test_a_run_workspace_capability_function_is_asked_before_the_agents(tmp_path: Path) -> None:
    agent = Agent(TestModel(), capabilities=[lambda ctx: LocalWorkspace(tmp_path)])
    run_level = ProviderWorkspaceCapability('run')

    result = await agent.run('go', capabilities=[lambda ctx: run_level])

    # Asked once before `for_run`, and once after it to check that it did not change the workspace.
    selected, _ = run_level.supplied
    assert result.workspace.backend is selected
    assert run_level.refs == [None, None]


async def test_an_unrecognized_history_ref_is_an_error_when_the_agent_has_workspace_capabilities() -> None:
    """Silently dropping the ref would put the conversation in a different environment than it continued from."""
    historical = ModelResponse(parts=[TextPart('old')], workspace_ref=WorkspaceRef(provider='gone', id='sb-1'))
    agent = Agent(TestModel(), capabilities=[ProviderWorkspaceCapability('first')])

    with pytest.raises(
        UserError,
        match=(
            r"The message history continues in workspace `gone:sb-1`, but none of the agent's workspace "
            r"capabilities recognized it\. Pass `workspace='new'` to start a fresh workspace, or pass the "
            r'workspace to continue in with `workspace=`\.'
        ),
    ):
        await agent.run('go', message_history=[historical])

    fresh = await agent.run('go', message_history=[historical], workspace='new')
    assert fresh.workspace.attached


@pytest.mark.parametrize('source', ['explicit', 'history'])
async def test_a_resolver_cannot_answer_a_ref_with_a_backend_that_would_create_a_fresh_one(source: str) -> None:
    class LazyResolver(AbstractCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend:
            return FakeWorkspace('lazy')

    ref = WorkspaceRef(provider='fake', id='existing')
    agent = Agent(TestModel(), capabilities=[LazyResolver()])
    with pytest.raises(
        UserError,
        match=r"`get_workspace` returned a different workspace than requested: asked for WorkspaceRef\(.*'existing'.*\), got ",
    ):
        if source == 'explicit':
            await agent.run('go', workspace=ref)
        else:
            await agent.run('go', message_history=[ModelResponse(parts=[TextPart('old')], workspace_ref=ref)])


async def test_a_gone_workspace_fails_on_first_use_and_new_recovers() -> None:
    def probe_each_turn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if any(isinstance(part, UserPromptPart) for part in messages[-1].parts):
            return ModelResponse(parts=[ToolCallPart('probe', {})])
        return ModelResponse(parts=[TextPart('done')])

    provider = InMemoryProvider()
    agent = Agent(FunctionModel(probe_each_turn), capabilities=[provider.capability()])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        return await ctx.workspace.working_dir()

    first = await agent.run('go')
    provider.environments.clear()  # the environment is destroyed between turns

    with pytest.raises(WorkspaceUnavailableError, match="environment 'env-1' does not exist"):
        await agent.run('go', message_history=first.all_messages())

    fresh = await agent.run('go', message_history=first.all_messages(), workspace='new')
    assert fresh.workspace.ref == WorkspaceRef(provider='fake', id='env-1')
    assert provider.log == ['create:env-1', 'create:env-1']


@posix_only
async def test_a_history_ref_is_offered_to_a_workspace_capability_that_exists_only_after_for_run(
    tmp_path: Path,
) -> None:
    ref = WorkspaceRef(provider='local', id=str(tmp_path))
    historical = ModelResponse(parts=[TextPart('old')], workspace_ref=ref)
    agent = Agent(TestModel(), deps_type=Path, capabilities=[lambda ctx: LocalWorkspace(ctx.deps)])

    continued = await agent.run('go', deps=tmp_path, message_history=[historical])
    assert continued.workspace.ref == ref

    with pytest.raises(UserError, match='The message history continues in workspace `local:'):
        await agent.run('go', deps=tmp_path / 'other', message_history=[historical])


async def test_an_explicit_ref_without_a_workspace_capability_is_an_error() -> None:
    agent = Agent(TestModel())

    with pytest.raises(
        UserError,
        match='Workspace `fake:remote` was passed to the run, but the agent has no workspace capability to resolve it',
    ):
        await agent.run('go', workspace=WorkspaceRef(provider='fake', id='remote'))


def test_has_get_workspace_mirrors_the_capability_tree() -> None:
    supplier = WorkspaceCapability()

    class Policy(WrapperCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return None  # pragma: no cover

    class Bundle(CombinedCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return None  # pragma: no cover

    assert supplier._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert not AbstractCapability[Any]()._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert CombinedCapability([AbstractCapability[Any](), supplier])._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert WrapperCapability(supplier)._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert not WrapperCapability(AbstractCapability[Any]())._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert Policy(AbstractCapability[Any]())._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert not CombinedCapability([AbstractCapability[Any]()])._has_get_workspace  # pyright: ignore[reportPrivateUsage]
    assert Bundle([AbstractCapability[Any]()])._has_get_workspace  # pyright: ignore[reportPrivateUsage]


async def test_new_workspace_ignores_the_ref_in_history() -> None:
    """`workspace='new'` mirrors `conversation_id='new'`: history's ref is not offered, so a fresh one is created."""
    capability = ProviderWorkspaceCapability('provider')
    agent = Agent(TestModel(), capabilities=[capability])
    historical = ModelResponse(parts=[TextPart('old')], workspace_ref=WorkspaceRef(provider='provider', id='existing'))

    result = await agent.run('go', message_history=[historical], workspace='new')

    assert capability.refs == [None]
    # Nothing used the fresh workspace, so the old ref is not carried forward either.
    assert result.response.workspace_ref is None


async def test_new_workspace_without_a_supplier_raises() -> None:
    """Unlike `None`, `'new'` is an explicit request, so an agent that cannot create a workspace says so."""
    agent = Agent(TestModel(), capabilities=[DecliningWorkspaceCapability()])

    with pytest.raises(UserError, match="`workspace='new'` needs a capability that can create a workspace"):
        await agent.run('go', workspace='new')


@posix_only
async def test_a_workspace_capability_cannot_be_deferred(tmp_path: Path) -> None:
    message = "supplies the run's workspace, which is chosen when the run starts, so it can't be deferred"
    with pytest.raises(UserError, match=f'`WrapperCapability` {message}'):
        Agent(TestModel(), capabilities=[WrapperCapability(LocalWorkspace(tmp_path), defer_loading=True, id='ws')])

    with pytest.raises(UserError, match=f'`LocalWorkspace` {message}'):
        Agent(TestModel(), capabilities=[LocalWorkspace(tmp_path, defer_loading=True)])


async def test_wrapper_composes_workspace_policy_over_combined_capability() -> None:
    provider = WorkspaceCapability()

    class Policy(WrapperCapability[Any]):
        def get_workspace(self, ctx: RunContext[Any], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            backend = super().get_workspace(ctx, ref=ref)
            return ReadOnlyWorkspace(Workspace(backend)) if backend is not None else None

    capability = Policy(CombinedCapability([provider]))
    agent = Agent(TestModel(call_tools=['probe']), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> None:
        await ctx.workspace.write_text('blocked.txt', 'nope')

    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await agent.run('go')
    assert provider.refs == [None]


class _Tagged(WrapperWorkspace):
    def __init__(self, wrapped: Workspace, tag: str) -> None:
        super().__init__(wrapped)
        self.tag = tag


class _WrapHook(AbstractCapability[Any]):
    """Records what the private wrap hook sees and tags the workspace it returns."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        self.seen: list[tuple[type[Workspace], bool, bool]] = []

    def _prepare_workspace(self, ctx: RunContext[Any], workspace: Workspace, *, explicit: bool) -> Workspace:
        self.seen.append((type(workspace), explicit, ctx.root_capability is not None))
        return _Tagged(workspace, self.tag)


async def test_prepare_workspace_hook_wraps_innermost_last_and_reports_explicit_workspaces() -> None:
    """The private hook composes like middleware and sees the composed per-run tree on the context.

    Not reachable through a public API: nothing first-party overrides it besides the durability
    capabilities, whose engine suites cover the observable behavior. This pins the plumbing they
    build on: the last capability wraps first (innermost), a wrapper capability forwards, the
    result is what tools and `result.workspace` see, and `explicit` tells a caller-supplied
    workspace from a capability-selected one.
    """
    first, last = _WrapHook('first'), _WrapHook('last')
    provider = WorkspaceCapability()
    agent = Agent(TestModel(), capabilities=[first, WrapperCapability(last), provider])

    result = await agent.run('go')

    outer = result.workspace
    assert isinstance(outer, _Tagged) and outer.tag == 'first'
    inner = outer.wrapped
    assert isinstance(inner, _Tagged) and inner.tag == 'last'
    assert inner.wrapped.backend is provider.backend
    assert first.seen == [(_Tagged, False, True)]
    assert last.seen == [(Workspace, False, True)]

    explicit = Workspace(FakeWorkspace('explicit'))
    second = await agent.run('again', workspace=explicit)
    second_inner = second.workspace
    assert isinstance(second_inner, _Tagged)
    second_inner = second_inner.wrapped
    assert isinstance(second_inner, _Tagged) and second_inner.wrapped is explicit
    assert last.seen[-1] == (Workspace, True, True)


async def test_declining_capability_leaves_the_run_workspace_unavailable() -> None:
    capability = DecliningWorkspaceCapability()
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        assert not ctx.workspace.attached
        await ctx.workspace.run(['true'])
        return 'unreachable'  # pragma: no cover

    with pytest.raises(WorkspaceUnavailableError, match='No workspace is attached'):
        await agent.run('go')
    assert capability.calls == 1


async def test_capability_backend_is_available_without_connecting_during_run_setup() -> None:
    capability = WorkspaceCapability()
    seen: list[Workspace] = []
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        seen.append(ctx.workspace)
        return 'ok'

    await agent.run('go')

    assert seen[0].backend is capability.backend
    assert capability.backend.create_calls == 0


async def test_failed_run_stamps_the_workspace_ref() -> None:
    backend = FakeWorkspace('failed')
    agent = Agent(_tool_call_model('explode'))

    @agent.tool
    async def explode(ctx: RunContext[Any]) -> str:
        await ctx.workspace.run(['true'])
        raise RuntimeError('boom')

    with capture_run_messages() as messages, pytest.raises(RuntimeError, match='boom'):
        await agent.run('go', workspace=backend)

    response = next(message for message in reversed(messages) if isinstance(message, ModelResponse))
    assert response.workspace_ref == backend.ref
    assert backend.ref is not None


async def test_cancelled_run_stamps_the_workspace_ref() -> None:
    backend = FakeWorkspace('cancelled')
    agent = Agent(_tool_call_model())
    entered = anyio.Event()
    captured_messages: list[ModelMessage] = []

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        await ctx.workspace.run(['true'])
        entered.set()
        await anyio.sleep_forever()
        return 'unreachable'  # pragma: no cover

    async with anyio.create_task_group() as tg:

        async def run_agent() -> None:
            with capture_run_messages() as captured:
                try:
                    await agent.run('go', workspace=backend)
                finally:
                    captured_messages.extend(captured)

        tg.start_soon(run_agent)
        await entered.wait()
        tg.cancel_scope.cancel()

    response = next(message for message in reversed(captured_messages) if isinstance(message, ModelResponse))
    assert response.workspace_ref == backend.ref
    assert backend.ref is not None


async def test_streamed_responses_keep_the_workspace_ref() -> None:
    ref = WorkspaceRef(provider='fake', id='streamed')
    backend = FakeWorkspace('streamed', ref=ref)
    agent = Agent(TestModel(custom_output_text='streamed'))

    async with agent.run_stream('go', workspace=Workspace(backend)) as result:
        responses = [response async for response in result.stream_response(debounce_by=None)]

    assert responses
    assert all(response.workspace_ref == ref for response in responses)


async def test_streamed_result_keeps_the_workspace_identity() -> None:
    backend = FakeWorkspace('streamed-result')
    workspace = ReadOnlyWorkspace(Workspace(backend))
    agent = Agent(TestModel(custom_output_text='streamed'))

    async with agent.run_stream('go', workspace=workspace) as result:
        await result.get_output()
        assert result.workspace is workspace


@posix_only
@pytest.mark.parametrize('consume', ['get_output', 'stream_text', 'stream_output', 'stream_response'])
async def test_settled_streamed_result_keeps_the_workspace(tmp_path: Path, consume: str) -> None:
    """Settling a TestModel stream preserves its usable, wrapped workspace without serializing it."""
    (tmp_path / 'artifact.txt').write_text('streamed artifact')
    workspace = ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
    agent = Agent(TestModel(custom_output_text='done'))

    async with agent.run_stream('go', workspace=workspace) as streamed:
        if consume == 'get_output':
            await streamed.get_output()
        elif consume == 'stream_text':
            async for _ in streamed.stream_text(debounce_by=None):
                pass
        elif consume == 'stream_output':
            async for _ in streamed.stream_output(debounce_by=None):
                pass
        else:
            async for _ in streamed.stream_response(debounce_by=None):
                pass
        result = streamed.result

    assert result.workspace is workspace
    assert await result.workspace.read_text('artifact.txt') == 'streamed artifact'
    with pytest.raises(WorkspaceReadOnlyError):
        await result.workspace.write_text('artifact.txt', 'changed')

    adapter = TypeAdapter(AgentRunResult[str])
    reloaded = adapter.validate_json(adapter.dump_json(result))
    assert reloaded.workspace.ref is None
    assert reloaded.response.workspace_ref == workspace.ref


def test_sync_streamed_result_keeps_the_workspace_identity() -> None:
    workspace = ReadOnlyWorkspace(Workspace(FakeWorkspace('sync-streamed-result')))
    agent = Agent(TestModel(custom_output_text='streamed'))

    with agent.run_stream_sync('go', workspace=workspace) as result:
        result.get_output()
        assert result.workspace is workspace


async def test_result_workspace_survives_after_run_replacement() -> None:
    workspace = ReadOnlyWorkspace(Workspace(FakeWorkspace('after-run')))

    class ReplaceResult(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            return replace(result, output='replaced')

    agent = Agent(TestModel(custom_output_text='original'), capabilities=[ReplaceResult()])
    result = await agent.run('go', workspace=workspace)

    assert result.output == 'replaced'
    assert result.workspace is workspace


async def test_result_workspace_is_the_outer_runs_when_after_run_returns_another_runs_result() -> None:
    inner_workspace = Workspace(FakeWorkspace('inner'))
    inner = Agent(TestModel(custom_output_text='inner'))

    class ReturnInnerResult(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            return await inner.run('go', workspace=inner_workspace)

    outer_workspace = Workspace(FakeWorkspace('outer'))
    agent = Agent(TestModel(custom_output_text='outer'), capabilities=[ReturnInnerResult()])
    result = await agent.run('go', workspace=outer_workspace)

    assert result.output == 'inner'
    assert result.workspace is outer_workspace


@pytest.mark.parametrize('fail', [False, True], ids=['success', 'error'])
async def test_late_after_run_workspace_ref_is_stamped_on_latest_response(fail: bool) -> None:
    backend = FakeWorkspace('late-after-run')

    class LateUse(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            assert ctx.workspace.ref is None
            await ctx.workspace.run(['after-run'])
            if fail:
                raise RuntimeError('late failure')
            return result

    agent = Agent(TestModel(custom_output_text='done'), capabilities=[LateUse()])
    with capture_run_messages() as captured:
        if fail:
            with pytest.raises(RuntimeError, match='late failure'):
                await agent.run('go', workspace=backend)
        else:
            await agent.run('go', workspace=backend)
    response = next(message for message in reversed(captured) if isinstance(message, ModelResponse))

    assert response.workspace_ref == backend.ref


async def test_no_prompt_response_clone_gets_late_workspace_ref() -> None:
    old_response = ModelResponse(parts=[TextPart('old')], workspace_ref=WorkspaceRef(provider='fake', id='old'))
    backend = FakeWorkspace('late-no-prompt')

    class LateUse(AbstractCapability[Any]):
        async def after_run(self, ctx: RunContext[Any], *, result: AgentRunResult[Any]) -> AgentRunResult[Any]:
            assert ctx.workspace.ref is None
            await ctx.workspace.run(['after-run'])
            return result

    result = await Agent(TestModel(custom_output_text='done'), capabilities=[LateUse()]).run(
        message_history=[old_response], workspace=backend
    )
    response = next(message for message in reversed(result.all_messages()) if isinstance(message, ModelResponse))

    assert response is not old_response
    assert response.workspace_ref == backend.ref
    assert old_response.workspace_ref == WorkspaceRef(provider='fake', id='old')


async def test_borrowed_short_circuit_response_keeps_its_original_workspace_ref() -> None:
    old_ref = WorkspaceRef(provider='fake', id='old')
    old_response = ModelResponse(parts=[TextPart('old')], workspace_ref=old_ref)
    backend = FakeWorkspace('borrowed-short-circuit')

    class ShortCircuit(AbstractCapability[Any]):
        async def wrap_run(self, ctx: RunContext[Any], *, handler: Any) -> AgentRunResult[str]:
            await ctx.workspace.run(['cached'])
            return AgentRunResult('cached')

    agent = Agent(TestModel(), capabilities=[ShortCircuit()])
    result = await agent.run('new', message_history=[old_response], workspace=backend)

    assert result.output == 'cached'
    assert old_response.workspace_ref == old_ref


async def test_copied_history_response_keeps_its_workspace_ref_when_the_model_fails() -> None:
    old_ref = WorkspaceRef(provider='fake', id='old')
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('old')]),
        ModelResponse(parts=[TextPart('old')], workspace_ref=old_ref),
    ]
    backend = FakeWorkspace('copied-history')

    class CopyHistory(AbstractCapability[Any]):
        async def before_model_request(self, ctx: RunContext[Any], request_context: Any) -> Any:
            await ctx.workspace.run(['used'])
            request_context.messages = [replace(message) for message in request_context.messages]
            return request_context

    def fail(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise RuntimeError('model failed')

    agent = Agent(FunctionModel(fail), capabilities=[CopyHistory()])
    with capture_run_messages() as captured:
        with pytest.raises(RuntimeError, match='model failed'):
            await agent.run('new', message_history=history, workspace=backend)
    copied = next(message for message in reversed(captured) if isinstance(message, ModelResponse))

    assert copied.parts == [TextPart('old')]
    assert copied.workspace_ref == old_ref


async def test_streamed_short_circuit_result_keeps_the_workspace_identity() -> None:
    workspace = ReadOnlyWorkspace(Workspace(FakeWorkspace('short-circuit')))

    class ShortCircuit(AbstractCapability[Any]):
        async def wrap_run(self, ctx: RunContext[Any], *, handler: Any) -> AgentRunResult[str]:
            return AgentRunResult('short-circuited')

    agent = Agent(TestModel(), capabilities=[ShortCircuit()])

    async with agent.run_stream('go', workspace=workspace) as result:
        assert await result.get_output() == 'short-circuited'
        assert result.workspace is workspace


async def test_interrupted_stream_history_keeps_the_workspace_ref() -> None:
    ref = WorkspaceRef(provider='fake', id='interrupted')
    backend = FakeWorkspace('interrupted', ref=ref)
    agent = Agent(TestModel(custom_output_text='hello world'))

    async with agent.run_stream('go', workspace=backend) as result:
        await anext(result.stream_response(debounce_by=None))
        await result.cancel()

    assert result.response.state == 'interrupted'
    assert result.response.workspace_ref == ref
    response = next(message for message in reversed(result.all_messages()) if isinstance(message, ModelResponse))
    assert response.workspace_ref == ref


async def test_no_prompt_history_response_is_copied_before_stamping_workspace_ref() -> None:
    original = ModelResponse(parts=[TextPart('finished')])
    backend = FakeWorkspace('history-copy', ref=WorkspaceRef(provider='fake', id='history-copy'))
    agent = Agent(TestModel(custom_output_text='unused'))

    result = await agent.run(message_history=[original], workspace=Workspace(backend))

    assert result.output == 'finished'
    assert original.workspace_ref is None
    response = next(message for message in reversed(result.all_messages()) if isinstance(message, ModelResponse))
    assert response is not original
    assert response.workspace_ref == backend.ref


async def test_no_prompt_unavailable_history_ref_is_copied() -> None:
    ref = WorkspaceRef(provider='missing', id='remote')
    original = ModelResponse(parts=[TextPart('finished')], workspace_ref=ref)
    result = await Agent(TestModel()).run(message_history=[original])

    assert result.response is not original
    assert original.workspace_ref == ref
    assert result.response.workspace_ref == ref


async def test_no_prompt_pending_tool_call_history_is_copied_before_execution() -> None:
    original = ModelResponse(parts=[ToolCallPart('probe', {})])
    history = [ModelRequest(parts=[UserPromptPart('go')]), original]
    backend = FakeWorkspace('pending')
    agent = Agent(TestModel(custom_output_text='done'))

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        return (await ctx.workspace.run(['true'])).stdout

    result = await agent.run(message_history=history, workspace=Workspace(backend))

    assert result.output == 'done'
    assert original.workspace_ref is None
    copied = next(message for message in result.all_messages() if isinstance(message, ModelResponse))
    assert copied is not original
    assert copied.workspace_ref == backend.ref


async def test_tool_result_event_sees_workspace_ref_after_lazy_acquisition() -> None:
    backend = FakeWorkspace('event')
    agent = Agent(TestModel(call_tools=['probe']))
    observed: list[WorkspaceRef | None] = []

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        await ctx.workspace.run(['true'])
        return 'ok'

    @agent.on_event(FunctionToolResultEvent)
    async def observe(ctx: RunContext[Any], event: FunctionToolResultEvent) -> None:
        response = next(message for message in reversed(ctx.messages) if isinstance(message, ModelResponse))
        observed.append(response.workspace_ref)

    await agent.run('go', workspace=backend)

    assert observed == [backend.ref]
    assert backend.ref is not None


async def test_deferred_approval_stamps_copied_response_after_workspace_acquisition() -> None:
    original_response: ModelResponse | None = None

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal original_response
        if len(messages) == 1:
            original_response = ModelResponse(parts=[ToolCallPart('probe', {})])
            return original_response
        return ModelResponse(parts=[TextPart('approved')])

    agent = Agent(FunctionModel(model), deps_type=type(None), output_type=[str, DeferredToolRequests])

    @agent.tool
    async def probe(ctx: RunContext[None]) -> str:
        if not ctx.tool_call_approved:
            raise ApprovalRequired
        return (await ctx.workspace.run(['true'])).stdout

    first = await agent.run('go')
    assert isinstance(first.output, DeferredToolRequests)
    assert original_response is not None
    assert original_response.workspace_ref is None

    backend = FakeWorkspace('approved')
    source_tool_response = next(message for message in first.all_messages() if isinstance(message, ModelResponse))
    second = await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={first.output.approvals[0].tool_call_id: ToolApproved()}),
        workspace=Workspace(backend),
    )

    assert second.output == 'approved'
    assert original_response.workspace_ref is None
    copied_tool_response = next(message for message in second.all_messages() if isinstance(message, ModelResponse))
    assert copied_tool_response is not source_tool_response
    assert copied_tool_response.workspace_ref == backend.ref


async def test_capability_can_supply_a_backend_for_an_explicit_ref() -> None:
    capability = ConnectOnlyWorkspaceCapability()
    agent = Agent(_tool_call_model(), capabilities=[capability])

    @agent.tool
    async def probe(ctx: RunContext[Any]) -> str:
        return (await ctx.workspace.run(['true'])).stdout

    result: AgentRunResult[Any] = await agent.run('go', workspace=WorkspaceRef(provider='fake', id='existing'))

    assert result.output == 'done'
    assert capability.ids == ['existing']
    assert result.workspace.ref == WorkspaceRef(provider='fake', id='existing')
    assert await result.workspace.working_dir() == '/workspace'

    # This capability only attaches: with no ref it declines and the run gets the unavailable default.
    without_ref: AgentRunResult[Any] = await Agent(TestModel(), capabilities=[capability]).run('go')

    assert not without_ref.workspace.attached
    assert capability.ids == ['existing']


@posix_only
async def test_shell_remove_refuses_canonical_root_via_alias(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    alias_parent = tmp_path / 'alias_parent'
    alias_parent.symlink_to(tmp_path, target_is_directory=True)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(root)))
    with pytest.raises(ValueError, match='workspace root'):
        await workspace.remove(str(alias_parent / 'root'))
    assert (root / 'safe').read_bytes() == b'safe'


@posix_only
async def test_shell_remove_refuses_the_root_in_any_case(tmp_path: Path) -> None:
    """A filesystem that ignores case (the macOS default) also names a root at `<base>/ws` as `<base>/WS` (#17416)."""
    base = tmp_path.resolve()
    root = base / 'ws'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(root)))
    for path in (base / 'WS', base.parent / base.name.upper()):
        with pytest.raises(ValueError, match='workspace root'):
            await workspace.remove(str(path))
    assert (root / 'safe').read_bytes() == b'safe'


@posix_only
async def test_move_and_copy_refuse_the_root_in_any_case(tmp_path: Path) -> None:
    """`normcase` folds case on Windows only, but the macOS default filesystem ignores case too."""
    base = tmp_path.resolve()
    root = base / 'ws'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    workspace = Workspace(LocalWorkspaceBackend(root))
    for operation in (workspace.move, workspace.copy):
        with pytest.raises(ValueError, match='the workspace root or its ancestor'):
            await operation(str(base / 'WS'), str(base / 'elsewhere'))
    assert (root / 'safe').read_bytes() == b'safe'


@posix_only
async def test_shell_remove_symlink_to_root_only_removes_link(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    alias = tmp_path / 'alias'
    alias.symlink_to(root, target_is_directory=True)
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(root)))
    await workspace.remove(str(alias))
    assert not alias.is_symlink()


@posix_only
async def test_shell_read_names_a_missing_utility(tmp_path: Path) -> None:
    """Without `dd`, reads fail naming it rather than as damaged output."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool in ('base64', 'cp', 'find', 'mkdir', 'mv', 'readlink', 'rm', 'tail', 'wc', 'head'):
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'a.txt').write_text('hello')
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(root, env={'PATH': str(bin_dir)})))
    with pytest.raises(WorkspaceError, match=r'^The workspace has no `dd`, which its file operations need'):
        await workspace.read_text('a.txt')


# The `read_range` tests run on local and fake workspaces: no provider request, so nothing to record.


@posix_only
async def test_shell_read_range_transfers_only_the_range(tmp_path: Path) -> None:
    """One command that returns the range alone, whatever the size of the file."""
    (tmp_path / 'big.log').write_bytes(b'0123456789' * 100_000)
    results: list[CommandResult] = []

    class RecordingBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            results.append(await super().run(command, shell=shell, env=env, timeout=timeout))
            return results[-1]

    workspace = Workspace(RecordingBackend(LocalWorkspaceBackend(tmp_path)))
    assert await workspace.read_range('big.log', offset=5, length=10) == b'5678901234'
    assert [len(result.stdout) < 100 for result in results] == [True]


class _NoRangeWorkspaceBackend(RunOnlyWorkspaceBackend, FilesystemOnlyWorkspaceBackend):
    """Commands and a native filesystem, as most sandboxes have, but no `SupportsReadRange`."""

    def __init__(self, inner: LocalWorkspaceBackend) -> None:
        super().__init__(inner)


@posix_only
@pytest.mark.parametrize('backend_type', [RunOnlyWorkspaceBackend, _NoRangeWorkspaceBackend])
@pytest.mark.parametrize('missing', ['head', 'tail'])
async def test_shell_read_range_names_a_missing_utility(
    tmp_path: Path, missing: str, backend_type: Callable[[LocalWorkspaceBackend], WorkspaceBackend]
) -> None:
    """Without `head` or `tail` a range fails naming it, never as an empty file."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    for tool in {'base64', 'cp', 'dd', 'find', 'head', 'mkdir', 'mv', 'readlink', 'rm', 'tail', 'wc'} - {missing}:
        found = shutil.which(tool)
        assert found is not None
        (bin_dir / tool).symlink_to(found)
    (tmp_path / 'a.txt').write_text('hello')
    workspace = Workspace(backend_type(LocalWorkspaceBackend(tmp_path, env={'PATH': str(bin_dir)})))
    message = (
        f'The workspace has no `{missing}`, which its file operations need: those its backend has no native method for'
    )
    with pytest.raises(WorkspaceError, match=f'^{message} run as shell commands'):
        await workspace.read_range('a.txt', length=5)


@posix_only
@pytest.mark.parametrize('kept', [4, 5])
async def test_shell_read_range_refuses_cut_off_output(tmp_path: Path, kept: int) -> None:
    """Output cut to valid base64 (4 characters) or invalid (5) is an error, never a short read."""
    (tmp_path / 'a.txt').write_text('hello')

    class CutOffBackend(RunOnlyWorkspaceBackend):
        async def run(
            self,
            command: str | Sequence[str],
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            result = await super().run(command, shell=shell, env=env, timeout=timeout)
            return replace(result, stdout=result.stdout[:kept])

    with pytest.raises(WorkspaceError, match='damaged or incomplete output'):
        await Workspace(CutOffBackend(LocalWorkspaceBackend(tmp_path))).read_range('a.txt', length=5)


@posix_only
@pytest.mark.parametrize('run_only', [False, True])
async def test_read_range_refuses_what_read_bytes_refuses(tmp_path: Path, run_only: bool) -> None:
    backend = LocalWorkspaceBackend(tmp_path)
    workspace = Workspace(RunOnlyWorkspaceBackend(backend) if run_only else backend)
    os.mkfifo(tmp_path / 'fifo')
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        with pytest.raises(OSError, match='not a regular file'):
            await workspace.read_range('fifo', length=1)
    with pytest.raises(ValueError, match='offset must not be negative'):
        await workspace.read_range('fifo', offset=-1, length=1)
    with pytest.raises(ValueError, match='length must be positive'):
        await workspace.read_range('fifo', length=0)


@posix_only
@pytest.mark.parametrize('run_only', [False, True])
async def test_read_range_at_the_edges(tmp_path: Path, run_only: bool) -> None:
    """Around the end of the file and, where no `tail` has to accept them, offsets no file can reach."""
    (tmp_path / 'a.txt').write_bytes(b'x' * 50)
    (tmp_path / 'empty').touch()
    backend = LocalWorkspaceBackend(tmp_path)
    workspace = Workspace(RunOnlyWorkspaceBackend(backend) if run_only else backend)
    # The shell read's 32-byte end marker is cut off for the lengths between 18 and 50.
    for length in (1, 17, 18, 19, 49, 50, 51):
        assert await workspace.read_range('a.txt', length=length) == b'x' * min(length, 50)
    for offset in (50, 51) if run_only else (50, 51, sys.maxsize, 2**64):
        assert await workspace.read_range('a.txt', offset=offset, length=5) == b''
        assert await workspace.read_range('empty', offset=offset, length=5) == b''


@posix_only
async def test_shell_read_range_reports_a_failed_read(tmp_path: Path) -> None:
    """A `tail` that fails part way is an error, not the end of the file."""
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    (bin_dir / 'tail').write_text('#!/bin/sh\nprintf partial\nexit 1\n')
    (bin_dir / 'tail').chmod(0o755)
    (tmp_path / 'a.txt').write_text('partial and the rest')
    env = {'PATH': f'{bin_dir}{os.pathsep}{os.environ["PATH"]}'}
    workspace = Workspace(RunOnlyWorkspaceBackend(LocalWorkspaceBackend(tmp_path, env=env)))
    with pytest.raises(WorkspaceError, match='damaged or incomplete output'):
        await workspace.read_range('a.txt', length=100)


@posix_only
async def test_read_range_applies_a_host_subclass_read_bytes(tmp_path: Path) -> None:
    class UppercaseBackend(LocalWorkspaceBackend):
        async def read_bytes(self, path: str) -> bytes:
            return (await super().read_bytes(path)).upper()

    (tmp_path / 'a.txt').write_text('hello')
    assert await Workspace(UppercaseBackend(tmp_path)).read_range('a.txt', offset=1, length=3) == b'ELL'


async def test_read_range_applies_a_wrappers_read_bytes() -> None:
    """Going straight to the backend would skip a wrapper's policy on reads, or its change to the bytes."""

    class UppercaseReads(WrapperWorkspace):
        async def read_bytes(self, path: str) -> bytes:
            return (await self.wrapped.read_bytes(path)).upper()

    backend = FilesystemOnlyWorkspaceBackend(FakeWorkspace('ranges'))
    await Workspace(backend).write_text('a.txt', 'hello')
    assert await Workspace(backend).read_range('a.txt', offset=1, length=3) == b'ell'
    for workspace in (UppercaseReads(Workspace(backend)), Workspace(UppercaseReads(Workspace(backend)))):
        assert await workspace.read_range('a.txt', offset=1, length=3) == b'ELL'
    with pytest.raises(WorkspaceUnavailableError, match='gone'):
        await Workspace(UnavailableWorkspace('gone')).read_range('/a.txt', length=1)


class FakeWindowsBackend:
    """A `'windows'` backend that records the commands it is asked to run, and where."""

    def __init__(self) -> None:
        self.runs: list[tuple[WorkspaceCommand, bool, str]] = []

    ref = WorkspaceRef(provider='windows', id='C:\\project')

    @property
    def workspace_platform(self) -> WorkspacePlatform:
        return 'windows'

    async def working_dir(self) -> str:
        return 'C:\\project'

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        raise NotImplementedError

    async def run_in_directory(
        self,
        command: WorkspaceCommand,
        *,
        cwd: str,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.runs.append((command, shell, cwd))
        return CommandResult(exit_code=0, stdout='', stderr='')

    async def stat(self, path: str) -> FileEntry:
        return FileEntry(name=ntpath.basename(path), path=path, is_dir=not path.endswith('.txt'), size=None)

    async def realpath(self, path: str) -> str:
        return ntpath.normpath(path)

    async def read_bytes(self, path: str) -> bytes:
        raise NotImplementedError

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError

    async def make_dir(self, path: str) -> None:
        raise NotImplementedError

    async def remove(self, path: str) -> None:
        raise NotImplementedError

    async def exists(self, path: str) -> bool:
        raise NotImplementedError


class TestWindowsPaths:
    @posix_only
    async def test_a_backend_is_posix_unless_it_says_otherwise(self, tmp_path: Path) -> None:
        workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        assert (workspace.platform, workspace.paths) == ('posix', posixpath)

    async def test_paths_resolve_as_windows_paths(self) -> None:
        workspace = Workspace(Workspace(FakeWindowsBackend()))
        assert (workspace.platform, workspace.paths) == ('windows', ntpath)
        assert await workspace.resolve('src/app.py') == 'C:\\project\\src\\app.py'
        assert await workspace.resolve('D:/data/../logs') == 'D:\\logs'
        # A path with a root but no drive is on the working directory's drive.
        assert await workspace.resolve('/') == 'C:\\'
        assert await workspace.resolve('app.py', base='C:\\other') == 'C:\\other\\app.py'
        with pytest.raises(ValueError, match='base must be an absolute path'):
            await workspace.resolve('app.py', base='other')
        assert await workspace.realpath('src\\..\\app.py') == 'C:\\project\\app.py'

    async def test_run_passes_the_directory_to_the_backend(self) -> None:
        """Without `sh`, `Workspace.run` can't change directory itself, so the backend starts the command there."""
        backend = FakeWindowsBackend()
        workspace = Workspace(backend)
        await workspace.run(['rg', '--files'], cwd='src')
        await workspace.run('Get-ChildItem', shell=True, cwd='C:\\project\\docs')
        assert backend.runs == [
            (['rg', '--files'], False, 'C:\\project\\src'),
            ('Get-ChildItem', True, 'C:\\project\\docs'),
        ]
        with pytest.raises(NotADirectoryError):
            await workspace.run(['rg'], cwd='notes.txt')
        with pytest.raises(TypeError):
            await workspace.run('rg', cwd='src')

    async def test_authority_of_a_windows_path(self) -> None:
        workspace = Workspace(FakeWindowsBackend())
        assert await workspace.authority_of('src\\app.py') == 'operator'
        assert await workspace.authority_of('D:\\elsewhere') == 'none'

    async def test_a_windows_backend_that_cannot_start_in_a_directory_fails_clearly(self) -> None:
        """Without `SupportsRunInDirectory`, `Workspace.run` would send a `'windows'` backend an `sh` `cd`."""

        class NoDirectoryBackend(FakeWindowsBackend):
            run_in_directory = None  # pyright: ignore[reportAssignmentType]

        workspace = Workspace(NoDirectoryBackend())
        with pytest.raises(UserError, match='must implement `SupportsRunInDirectory`'):
            await workspace.run(['rg'], cwd='src')

    async def test_move_and_copy_refuse_the_working_directory_in_any_case(self) -> None:
        """Windows filesystems ignore case, so `C:\\PROJECT` is the working directory `C:\\project`."""
        workspace = Workspace(FakeWindowsBackend())
        for operation in (workspace.move, workspace.copy):
            for root in ('C:\\PROJECT', 'c:/Project', 'C:\\'):
                with pytest.raises(ValueError, match='the workspace root or its ancestor'):
                    await operation(root, 'D:\\elsewhere')


@posix_only
def test_windows_workspace_needs_windows(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match='only runs on Windows'):
        WindowsWorkspaceBackend(tmp_path)
    with pytest.raises(NotImplementedError, match='only runs on Windows'):
        WindowsWorkspace(tmp_path)


async def test_a_backend_with_commands_moves_and_copies_without_running_one() -> None:
    """A file operation never becomes a command, which a sandbox or a command approval policy would see."""
    backend = FakeWorkspace('commands', {'/workspace/a.txt': b'a'})
    workspace = Workspace(backend)

    await workspace.copy('a.txt', 'b.txt')
    await workspace.move('a.txt', 'c.txt')

    assert backend.files == {'/workspace/b.txt': b'a', '/workspace/c.txt': b'a'}
    assert backend.commands == []


class _CaseFoldingWorkspace(FakeWorkspace):
    """A filesystem that ignores case but keeps it, like macOS's: every spelling of a path names the same file."""

    def _stored(self, path: str) -> str:
        return next((stored for stored in self.files if stored.casefold() == path.casefold()), path)

    async def read_bytes(self, path: str) -> bytes:
        return await super().read_bytes(self._stored(path))

    async def write_bytes(self, path: str, data: bytes) -> None:
        await super().write_bytes(self._stored(path), data)

    async def stat(self, path: str) -> FileEntry:
        return await super().stat(self._stored(path))

    async def remove(self, path: str) -> None:
        await super().remove(self._stored(path))


class _OwnWritesWorkspace(WrapperWorkspace):
    """A wrapper that overrides a file method, so `move` goes through its file methods."""

    async def write_bytes(self, path: str, data: bytes) -> None:
        await super().write_bytes(path, data)


@pytest.mark.parametrize('wrapped', [False, True])
async def test_a_move_to_another_case_keeps_the_file(wrapped: bool) -> None:
    """On a filesystem that ignores case, writing the file onto its new spelling and removing the old one loses it."""
    backend = _CaseFoldingWorkspace('case-folding', {'/workspace/notes.txt': b'notes'})
    workspace = _OwnWritesWorkspace(Workspace(backend)) if wrapped else Workspace(backend)
    await workspace.move('notes.txt', 'Notes.txt')
    assert backend.files == {'/workspace/Notes.txt': b'notes'}


async def test_a_move_to_another_case_replaces_that_file_where_case_matters() -> None:
    backend = FakeWorkspace('case-sensitive', {'/workspace/A.txt': b'A', '/workspace/a.txt': b'a'})
    await Workspace(backend).move('A.txt', 'a.txt')
    assert backend.files == {'/workspace/a.txt': b'A'}


@pytest.mark.parametrize('wrapped', [False, True])
async def test_a_directory_into_itself_in_another_case_is_refused(wrapped: bool) -> None:
    """On a filesystem that ignores case, `SRC/inner` is inside `src`, so a composed move would remove the copy too."""
    files = {'/workspace/src/a.txt': b'a'}
    backend = _CaseFoldingWorkspace('case-folding', files.copy())
    workspace = _OwnWritesWorkspace(Workspace(backend)) if wrapped else Workspace(backend)

    for operation in (workspace.move, workspace.copy):
        with pytest.raises(ValueError, match='onto or into itself'):
            await operation('src', 'SRC/inner')
        assert backend.files == files


class _RefusesRemovingTheOldName(WrapperWorkspace):
    async def remove(self, path: str) -> None:
        if path == '/workspace/notes.txt':
            raise WorkspaceReadOnlyError(f'no removing {path!r}')
        await super().remove(path)


class _RefusesWritingTheNewName(WrapperWorkspace):
    async def write_bytes(self, path: str, data: bytes) -> None:
        if path == '/workspace/Notes.txt':
            raise WorkspaceReadOnlyError(f'no writing {path!r}')
        await super().write_bytes(path, data)


@pytest.mark.parametrize('wrapper', [_RefusesRemovingTheOldName, _RefusesWritingTheNewName])
async def test_a_refused_move_to_another_case_leaves_the_file_where_it_was(wrapper: type[WrapperWorkspace]) -> None:
    """The temporary sibling goes, and a file already removed from its old name is put back there."""
    backend = FakeWorkspace('case-refused', {'/workspace/notes.txt': b'notes'})

    with pytest.raises(WorkspaceReadOnlyError, match=r'^no '):
        await wrapper(Workspace(backend)).move('notes.txt', 'Notes.txt')

    assert backend.files == {'/workspace/notes.txt': b'notes'}


class _FailingWriteBackend(FilesystemOnlyWorkspaceBackend):
    """A filesystem-only backend whose writes to one path fail."""

    def __init__(self, inner: FakeWorkspace, failing: str) -> None:
        super().__init__(inner)
        self.failing = failing

    async def write_bytes(self, path: str, data: bytes) -> None:
        if path == self.failing:
            raise PermissionError(path)
        await super().write_bytes(path, data)


async def test_a_tree_copy_that_fails_partway_removes_what_it_wrote() -> None:
    """Only the tree this call created goes: `src` and everything else stay."""
    files = {'/workspace/src/a.txt': b'a', '/workspace/src/sub/b.txt': b'b', '/workspace/other.txt': b'o'}
    inner = FakeWorkspace('failing-tree', files.copy())
    workspace = Workspace(_FailingWriteBackend(inner, '/workspace/dst/sub/b.txt'))

    for operation in (workspace.copy, workspace.move):
        with pytest.raises(PermissionError):
            await operation('src', 'dst')
        assert inner.files == files
        assert not await workspace.exists('dst')


class _RacingWriteBackend(_FailingWriteBackend):
    """A backend where someone else writes into the destination tree just before the failing write."""

    async def write_bytes(self, path: str, data: bytes) -> None:
        if path == self.failing:
            await super().write_bytes('/workspace/dst/theirs.txt', b't')
        await super().write_bytes(path, data)


async def test_a_tree_copy_that_fails_partway_keeps_what_someone_else_wrote_there() -> None:
    """A failed copy removes only what it created, not a directory someone else filled meanwhile."""
    files = {'/workspace/src/a.txt': b'a', '/workspace/src/sub/b.txt': b'b'}
    inner = FakeWorkspace('racing-tree', files.copy())
    workspace = Workspace(_RacingWriteBackend(inner, '/workspace/dst/sub/b.txt'))

    with pytest.raises(PermissionError):
        await workspace.copy('src', 'dst')

    assert inner.files == {**files, '/workspace/dst/theirs.txt': b't'}
    assert '/workspace/dst/sub' not in inner.directories


class _RacingDirBackend(_FailingWriteBackend):
    """A backend where someone else makes a directory of the destination tree as soon as the copy makes `dst`."""

    async def make_dir(self, path: str) -> None:
        await super().make_dir(path)
        if path == '/workspace/dst':
            await super().make_dir('/workspace/dst/sub')


@pytest.mark.parametrize('failing', ['', '/workspace/dst/sub/b.txt'])
async def test_a_tree_copy_into_a_directory_someone_else_made_keeps_it(failing: str) -> None:
    """A file the copy writes into a directory it didn't make is only its own once written; that directory stays."""
    files = {'/workspace/src/a.txt': b'a', '/workspace/src/sub/b.txt': b'b'}
    inner = FakeWorkspace('racing-dir', files.copy())
    workspace = Workspace(_RacingDirBackend(inner, failing))

    if not failing:
        await workspace.copy('src', 'dst')
        assert inner.files == {**files, '/workspace/dst/a.txt': b'a', '/workspace/dst/sub/b.txt': b'b'}
        return
    with pytest.raises(PermissionError):
        await workspace.copy('src', 'dst')
    assert inner.files == files
    assert '/workspace/dst/sub' in inner.directories


class _ListsAnOddEntryBackend(FilesystemOnlyWorkspaceBackend):
    """A filesystem-only backend whose listing of `/workspace/src` has one more entry, as a broken parser might."""

    def __init__(self, inner: FakeWorkspace, entry: FileEntry) -> None:
        super().__init__(inner)
        self.entry = entry

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        entries = await super().list_dir(path)
        return [*entries, self.entry] if path == '/workspace/src' else entries


@pytest.mark.parametrize(
    ('name', 'path'),
    [
        ('', '/workspace/src'),
        ('.', '/workspace/src'),
        ('..', '/workspace'),
        ('sub/secret.txt', '/workspace/src/sub/secret.txt'),
        ('note\nsecret.txt', '/workspace/src/note\nsecret.txt'),
        ('note\rsecret.txt', '/workspace/src/note\rsecret.txt'),
        ('note\u2028secret.txt', '/workspace/src/note\u2028secret.txt'),
        ('note\u2029secret.txt', '/workspace/src/note\u2029secret.txt'),
        # A link name split at a line break leaves its second half as a path relative to the working directory.
        ('secret.txt', 'secret.txt'),
        ('secret.txt', '/workspace/secret.txt'),
    ],
)
async def test_a_tree_copy_refuses_a_listed_entry_outside_the_directory(name: str, path: str) -> None:
    """An entry that isn't a direct child of the listed directory fails the copy before anything is written."""
    files = {'/workspace/src/a.txt': b'a', '/workspace/secret.txt': b's'}
    inner = FakeWorkspace('odd-entry', files.copy())
    workspace = Workspace(_ListsAnOddEntryBackend(inner, FileEntry(name=name, path=path, is_dir=False, size=None)))

    for operation in (workspace.copy, workspace.move):
        with pytest.raises(WorkspaceError, match=r"^cannot copy '/workspace/src': its listing has an entry "):
            await operation('src', 'dst')
        assert inner.files == files
        assert not await workspace.exists('dst')


class _MovingBackend(FilesystemOnlyWorkspaceBackend):
    """A filesystem-only backend that can move files but not copy them."""

    def __init__(self, inner: FakeWorkspace, *, fail: bool = False) -> None:
        super().__init__(inner)
        self.fail = fail
        self.moves: list[tuple[str, str]] = []

    async def move(self, src: str, dst: str) -> None:
        self.moves.append((src, dst))
        if self.fail:
            raise PermissionError(dst)
        await self.write_bytes(dst, await self.read_bytes(src))
        await self.remove(src)


async def test_a_copy_moves_each_file_into_place_when_the_backend_can_move() -> None:
    inner = FakeWorkspace('moving', {'/workspace/src/a.txt': b'a', '/workspace/src/sub/b.txt': b'b'})
    backend = _MovingBackend(inner)
    workspace = Workspace(backend)

    await workspace.copy('src', 'dst')

    assert inner.files == {
        '/workspace/src/a.txt': b'a',
        '/workspace/src/sub/b.txt': b'b',
        '/workspace/dst/a.txt': b'a',
        '/workspace/dst/sub/b.txt': b'b',
    }
    assert sorted(backend.moves, key=lambda move: move[1]) == [
        (IsStr(regex=r'/workspace/dst/\.pydantic-ai-\w+\.tmp'), '/workspace/dst/a.txt'),
        (IsStr(regex=r'/workspace/dst/sub/\.pydantic-ai-\w+\.tmp'), '/workspace/dst/sub/b.txt'),
    ]

    # A move is the backend's own.
    backend.moves.clear()
    await workspace.move('dst/a.txt', 'moved.txt')
    assert backend.moves == [('/workspace/dst/a.txt', '/workspace/moved.txt')]


async def test_a_copy_removes_its_partial_file_when_the_backends_move_fails() -> None:
    inner = FakeWorkspace('failing', {'/workspace/a.txt': b'a'})

    with pytest.raises(PermissionError):
        await Workspace(_MovingBackend(inner, fail=True)).copy('a.txt', 'b.txt')

    assert inner.files == {'/workspace/a.txt': b'a'}


class _CopyingBackend(FilesystemOnlyWorkspaceBackend):
    """A filesystem-only backend that can copy files but not move them."""

    def __init__(self, inner: FakeWorkspace) -> None:
        super().__init__(inner)
        self.copies: list[tuple[str, str]] = []

    async def copy(self, src: str, dst: str) -> None:
        self.copies.append((src, dst))
        await self.write_bytes(dst, await self.read_bytes(src))


async def test_a_move_uses_the_backends_own_copy_when_it_cannot_move() -> None:
    inner = FakeWorkspace('copying', {'/workspace/a.txt': b'a', '/workspace/dir/b.txt': b'b'})
    backend = _CopyingBackend(inner)
    workspace = Workspace(backend)

    await workspace.move('a.txt', 'b.txt')

    assert backend.copies == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/b.txt': b'a', '/workspace/dir/b.txt': b'b'}

    # The same refusals as a native move run first, and nothing is copied or removed.
    with pytest.raises(IsADirectoryError):
        await workspace.move('b.txt', 'dir')
    assert backend.copies == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/b.txt': b'a', '/workspace/dir/b.txt': b'b'}

    # A case-only rename still goes through a temporary sibling, which is safe where case is ignored.
    await workspace.move('b.txt', 'B.txt')
    assert backend.copies == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/B.txt': b'a', '/workspace/dir/b.txt': b'b'}

    # A wrapper that overrides a file method moves through its own file methods, not the backend's copy.
    await _OwnWritesWorkspace(workspace).move('B.txt', 'c.txt')
    assert backend.copies == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/c.txt': b'a', '/workspace/dir/b.txt': b'b'}


async def test_a_plain_wrapper_uses_the_backends_own_move() -> None:
    inner = FakeWorkspace('wrapped', {'/workspace/a.txt': b'a'})
    backend = _MovingBackend(inner)

    await WrapperWorkspace(Workspace(backend)).move('a.txt', 'b.txt')

    assert backend.moves == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/b.txt': b'a'}


class _LoggedWrites(WrapperWorkspace):
    """A wrapper overriding `write_bytes`, so its `move` and `copy` go through its file methods."""

    def __init__(self, wrapped: Workspace) -> None:
        super().__init__(wrapped)
        self.writes: list[str] = []

    async def write_bytes(self, path: str, data: bytes) -> None:
        self.writes.append(path)
        await self.wrapped.write_bytes(path, data)


def _local_tree(root: Path) -> dict[str, str | None]:
    """Every entry under `root`, with a file's text, `None` for a directory and `'-> target'` for a symlink."""
    return {
        path.relative_to(root).as_posix(): (
            f'-> {os.readlink(path)}' if path.is_symlink() else path.read_text() if path.is_file() else None
        )
        for path in sorted(root.rglob('*'))
    }


@posix_only
async def test_a_tree_copy_through_file_methods_refuses_a_directory_symlink_before_writing(tmp_path: Path) -> None:
    """Copying what a directory symlink leads to could recurse without end, or copy a tree into itself."""
    (tmp_path / 'tree' / 'sub').mkdir(parents=True)
    (tmp_path / 'tree' / 'a.txt').write_text('a')
    (tmp_path / 'tree' / 'sub' / 'loop').symlink_to('..', target_is_directory=True)
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'b.txt').write_text('b')
    (tmp_path / 'link').symlink_to('src', target_is_directory=True)
    before = _local_tree(tmp_path)
    logged = _LoggedWrites(Workspace(LocalWorkspaceBackend(tmp_path)))

    for operation in (logged.copy, logged.move):
        with pytest.raises(OSError, match='a symlink to a directory, without a backend that copies itself'):
            await operation('tree', 'copied')
        with pytest.raises(ValueError, match=r"^cannot copy '\S+/link' into itself$"):
            await operation('link', 'src/out')

    assert _local_tree(tmp_path) == before
    assert logged.writes == []


@posix_only
async def test_a_wrapper_overriding_file_methods_gets_move_and_copy_through_them(tmp_path: Path) -> None:
    """The wrapped workspace's own move and copy would skip the wrapper's `write_bytes`, and with it its policy."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')

    def tree() -> dict[str, str | None]:
        return _local_tree(tmp_path)

    class NoWrites(WrapperWorkspace):
        async def write_bytes(self, path: str, data: bytes) -> None:
            raise WorkspaceReadOnlyError(f'no writes to {path!r}')

    blocked = NoWrites(Workspace(LocalWorkspaceBackend(tmp_path)))
    for operation in (blocked.move, blocked.copy, Workspace(blocked).move, Workspace(blocked).copy):
        with pytest.raises(WorkspaceReadOnlyError, match='no writes'):
            await operation('a.txt', 'b.txt')
    assert tree() == {'a.txt': 'a', 'dir': None, 'dir/x.txt': 'x'}

    logged = _LoggedWrites(Workspace(LocalWorkspaceBackend(tmp_path)))
    await logged.copy('dir', 'copied')
    await logged.move('a.txt', 'b.txt')

    root = tmp_path.resolve()
    assert logged.writes == [str(root / 'copied' / 'x.txt'), str(root / 'b.txt')]
    assert tree() == {'b.txt': 'a', 'copied': None, 'copied/x.txt': 'x', 'dir': None, 'dir/x.txt': 'x'}


@posix_only
async def test_a_wrapper_refuses_a_symlink_at_the_destination_before_touching_anything(tmp_path: Path) -> None:
    """Removing the link and writing the file aren't one step a wrapper checks, so a refused write would lose it."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'b.txt').write_text('b')
    (tmp_path / 'to_b').symlink_to('b.txt')
    before = _local_tree(tmp_path)

    class RefusesTheDestination(_LoggedWrites):
        """Allows a write beside the link, and removing it, but not a write to the link's own path."""

        def __init__(self, wrapped: Workspace) -> None:
            super().__init__(wrapped)
            self.removed: list[str] = []

        async def write_bytes(self, path: str, data: bytes) -> None:  # pragma: no cover
            if path.endswith('to_b'):
                raise WorkspaceReadOnlyError(f'no writes to {path!r}')
            await super().write_bytes(path, data)

        async def remove(self, path: str) -> None:  # pragma: no cover
            self.removed.append(path)
            await self.wrapped.remove(path)

    wrapper = RefusesTheDestination(Workspace(LocalWorkspaceBackend(tmp_path)))
    link = tmp_path.resolve() / 'to_b'
    for operation in (wrapper.copy, wrapper.move, Workspace(wrapper).copy):
        with pytest.raises(
            FileExistsError,
            match=rf"^cannot replace a symlink at '{re.escape(str(link))}' through RefusesTheDestination; remove it first$",
        ):
            await operation('a.txt', 'to_b')

    assert _local_tree(tmp_path) == before
    assert (wrapper.writes, wrapper.removed) == ([], [])


class _RefusesMakingDirs(WrapperWorkspace):
    async def make_dir(self, path: str) -> None:
        raise PermissionError(f'no directory at {path!r}')


class _RefusesReading(WrapperWorkspace):
    async def read_bytes(self, path: str) -> bytes:
        raise PermissionError(f'no reading {path!r}')


class _HidesPrivate(WrapperWorkspace):
    async def resolve(self, path: str, *, base: str | None = None) -> str:
        resolved = await super().resolve(path, base=base)
        if posixpath.basename(resolved) == 'private':
            raise PermissionError(f'no access to {resolved!r}')
        return resolved


@posix_only
@pytest.mark.parametrize('wrapper', [_RefusesMakingDirs, _RefusesReading, _HidesPrivate])
async def test_a_wrapper_overriding_any_file_method_gets_move_and_copy_through_it(
    tmp_path: Path, wrapper: type[WrapperWorkspace]
) -> None:
    """The local backend's own copy would succeed, skipping the wrapper's policy on directories, reads or paths."""
    (tmp_path / 'dir' / 'private').mkdir(parents=True)
    (tmp_path / 'dir' / 'x.txt').write_text('x')
    (tmp_path / 'dir' / 'private' / 'y.txt').write_text('y')
    before = _local_tree(tmp_path)
    workspace = Workspace(wrapper(Workspace(LocalWorkspaceBackend(tmp_path))))

    for operation in (workspace.copy, workspace.move):
        with pytest.raises(PermissionError, match=r'^no '):
            await operation('dir', 'copied')

    assert _local_tree(tmp_path) == before


class _GuardsTransfers(WrapperWorkspace):
    """A wrapper whose policy is only its own `move` and `copy`."""

    async def move(self, src: str, dst: str) -> None:
        raise PermissionError(f'no moving {src!r}')

    async def copy(self, src: str, dst: str) -> None:
        raise PermissionError(f'no copying {src!r}')


@posix_only
async def test_an_outer_wrapper_never_builds_a_transfer_past_an_inner_transfer_policy(tmp_path: Path) -> None:
    """Building `move` from file methods would skip the inner wrapper's own `move`, so it raises before any change."""
    (tmp_path / 'a.txt').write_text('a')
    guard = _GuardsTransfers(Workspace(LocalWorkspaceBackend(tmp_path)))
    for operation in (guard.move, guard.copy):
        with pytest.raises(PermissionError, match=r'^no '):
            await operation('a.txt', 'b.txt')

    logged = _LoggedWrites(guard)
    for verb, operation in (('move', logged.move), ('copy', logged.copy), ('move', Workspace(logged).move)):
        with pytest.raises(
            UserError,
            match=rf'^Cannot {verb} through `_LoggedWrites`: the wrapped `_GuardsTransfers` overrides `{verb}` but none',
        ):
            await operation('a.txt', 'b.txt')
    assert _local_tree(tmp_path) == {'a.txt': 'a'}
    assert logged.writes == []

    # A wrapper that applies its policy in its file methods too is honored through them.
    read_only = _LoggedWrites(ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))))
    with pytest.raises(WorkspaceReadOnlyError):
        await read_only.copy('a.txt', 'b.txt')
    assert _local_tree(tmp_path) == {'a.txt': 'a'}
