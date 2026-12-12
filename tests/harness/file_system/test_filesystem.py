"""Tests for the FileSystem capability and FileSystemToolset."""

from __future__ import annotations

import dataclasses
import errno
import gc
import hashlib
import inspect
import ntpath
import os
import posixpath
import re
import socket
import stat
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import anyio
import anyio.lowlevel
import pytest
from inline_snapshot import snapshot
from PIL import Image

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, on_event
from pydantic_ai.exceptions import ModelRetry, ToolFailed, UserError
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    FileEntry,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    UnavailableWorkspace,
    Workspace,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import HarnessDeprecationWarning
from pydantic_ai_harness._workspace import READ_ONLY_FAILURE
from pydantic_ai_harness.file_system import (
    DEFAULT_TOOL_NAMES,
    FILE_SYSTEM_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
    RIPGREP_TOOL_NAMES,
    FilesSearchedEvent,
    FileSystem,
)
from pydantic_ai_harness.file_system._toolset import (
    _NOT_A_PATH,  # pyright: ignore[reportPrivateUsage]
    _OUTSIDE_WORKSPACE,  # pyright: ignore[reportPrivateUsage]
    FileSystemToolset,
    _sanitize_recoverable_error,  # pyright: ignore[reportPrivateUsage]
)
from pydantic_ai_harness.shell._toolset import ShellToolset
from tests.harness.conftest import IsStr

from ...workspace_fakes import RunOnlyWorkspaceBackend
from .._tool_calls import call_tool, call_tools, combined_leaves
from .conftest import tools_path


class ReadOnlyMount(LocalWorkspaceBackend):
    """A workspace whose environment refuses writes without advertising `read_only`, like a read-only mount."""

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise WorkspaceReadOnlyError('read-only mount')

    async def make_dir(self, path: str) -> None:
        raise WorkspaceReadOnlyError('read-only mount')


class CountingWorkspace(LocalWorkspaceBackend):
    """A local workspace that counts `working_dir` and `realpath` calls."""

    working_dir_calls = 0
    realpath_calls = 0

    async def working_dir(self) -> str:
        self.working_dir_calls += 1
        return await super().working_dir()

    async def realpath(self, path: str) -> str:
        self.realpath_calls += 1
        return await super().realpath(path)


class SlottedWorkspace:
    """A structural backend that cannot be weakly referenced, delegating to `inner` the members a read uses.

    It doesn't subclass the protocols, since a class without `__slots__` among its bases would give it `__weakref__`.
    """

    __slots__ = ('_inner',)

    def __init__(self, inner: LocalWorkspaceBackend) -> None:
        self._inner = inner

    @property
    def ref(self) -> WorkspaceRef | None:
        raise NotImplementedError  # pragma: no cover

    async def working_dir(self) -> str:
        return await self._inner.working_dir()

    async def read_bytes(self, path: str) -> bytes:
        return await self._inner.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError  # pragma: no cover

    async def stat(self, path: str) -> FileEntry:
        return await self._inner.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError  # pragma: no cover

    async def make_dir(self, path: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def remove(self, path: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def exists(self, path: str) -> bool:
        raise NotImplementedError  # pragma: no cover

    async def realpath(self, path: str) -> str:
        return await self._inner.realpath(path)


class SymlinkedWorkingDir(LocalWorkspaceBackend):
    """A backend that reports its working directory through a symlink rather than canonically."""

    def __init__(self, link: Path) -> None:
        super().__init__(link)
        self.link = link

    async def working_dir(self) -> str:
        return self.link.as_posix()


class FailingWorkspace(LocalWorkspaceBackend):
    """A local workspace whose named operations raise a given error, on paths ending in `where`."""

    def __init__(self, working_dir: Path, failures: dict[str, Exception], *, where: str = '') -> None:
        super().__init__(working_dir)
        self.failures = failures
        self.where = where

    def _fail(self, operation: str, path: str) -> None:
        if (error := self.failures.get(operation)) is not None and path.endswith(self.where):
            raise error

    async def write_bytes(self, path: str, data: bytes) -> None:
        self._fail('write_bytes', path)
        await super().write_bytes(path, data)

    async def make_dir(self, path: str) -> None:
        self._fail('make_dir', path)
        await super().make_dir(path)

    async def read_bytes(self, path: str) -> bytes:
        self._fail('read_bytes', path)
        return await super().read_bytes(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        self._fail('list_dir', path)
        return await super().list_dir(path)

    async def realpath(self, path: str) -> str:
        self._fail('realpath', path)
        return await super().realpath(path)


class FilesystemOnlyWorkspace:
    """Storage without commands or file sizes in listings: the shape of an object-store backend.

    Custom storage plugs in as a workspace backend; the tools need only the filesystem methods.
    """

    def __init__(self, working_dir: Path | LocalWorkspaceBackend) -> None:
        self._local = (
            working_dir if isinstance(working_dir, LocalWorkspaceBackend) else LocalWorkspaceBackend(working_dir)
        )

    @property
    def ref(self) -> WorkspaceRef | None:
        return None

    async def working_dir(self) -> str:
        return await self._local.working_dir()

    async def read_bytes(self, path: str) -> bytes:
        return await self._local.read_bytes(path)

    async def write_bytes(self, path: str, data: bytes) -> None:
        await self._local.write_bytes(path, data)

    async def stat(self, path: str) -> FileEntry:
        return await self._local.stat(path)

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return [replace(entry, size=None) for entry in await self._local.list_dir(path)]

    async def make_dir(self, path: str) -> None:
        await self._local.make_dir(path)

    async def remove(self, path: str) -> None:
        await self._local.remove(path)  # pragma: no cover -- no tool removes files

    async def exists(self, path: str) -> bool:
        return await self._local.exists(path)


def _reported_hash(result: str | list[str | BinaryContent]) -> str:
    """Extract the content hash a tool reports, from a `[hash:xxxx]` suffix."""
    assert isinstance(result, str)
    return result.partition('hash:')[2].split()[0].rstrip(']')


def _hash(text: str) -> str:
    """The documented content hash of `text` as the tools write it: SHA-256 of its UTF-8 bytes, first 12 hex chars."""
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class TestReadFileLineFormat:
    """`read_file` numbers each line and tells the model where to continue reading."""

    @pytest.mark.parametrize(
        ('text', 'offset', 'limit', 'expected'),
        [
            pytest.param('a\nb\nc\n', 1, None, '     1\ta\n     2\tb\n     3\tc\n', id='numbered-from-one'),
            pytest.param('no newline', 1, None, '     1\tno newline\n', id='no-trailing-newline'),
            pytest.param('a\nb\nc\n', 1, 3, '     1\ta\n     2\tb\n     3\tc\n', id='exact-fit'),
            pytest.param('a\nb\nc\n', 2, 2, '     2\tb\n     3\tc\n', id='exact-fit-from-offset'),
            pytest.param('a\nb\nc\n', 3, None, '     3\tc\n', id='offset-is-the-last-line'),
            pytest.param(
                'a\nb\nc\n',
                1,
                2,
                '     1\ta\n     2\tb\n... (1 more lines. Use offset=3 to continue reading.)\n',
                id='one-line-remaining',
            ),
            pytest.param(
                'a\nb\nc\nd\ne\n',
                3,
                2,
                '     3\tc\n     4\td\n... (1 more lines. Use offset=5 to continue reading.)\n',
                id='window-from-offset',
            ),
        ],
    )
    async def test_lines_are_numbered_with_a_continuation_hint(
        self, tmp_path: Path, text: str, offset: int, limit: int | None, expected: str
    ) -> None:
        (tmp_path / 'f.txt').write_text(text)
        lines = len(text.splitlines())
        result = await _unhashed_toolset().read_file(
            'f.txt', offset=offset, limit=limit, workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert result == f'[f.txt | {lines} lines]\n{expected}'

    async def test_continuation_hint_names_the_next_offset(self, tmp_path: Path) -> None:
        (tmp_path / 'f.txt').write_text('\n'.join(f'line{i}' for i in range(10)))
        result = await _unhashed_toolset().read_file('f.txt', limit=3, workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, str)
        assert result.endswith('     3\tline2\n... (7 more lines. Use offset=4 to continue reading.)\n')

    async def test_paging_by_the_hint_reads_every_line_once(self, tmp_path: Path) -> None:
        (tmp_path / 'f.txt').write_text(''.join(f'line{i}\n' for i in range(1, 11)))
        toolset, ws = _unhashed_toolset(), LocalWorkspaceBackend(tmp_path)
        numbers: list[int] = []
        offset: int | None = 1
        # The length bound turns a hint that never advances into a failure instead of a hang.
        while offset is not None and len(numbers) <= 10:
            result = await toolset.read_file('f.txt', offset=offset, limit=3, workspace=ws)
            assert isinstance(result, str)
            body = result.splitlines()[1:]
            numbers += [int(line.split('\t')[0]) for line in body if '\t' in line]
            hint = body[-1]
            offset = int(hint.split('offset=')[1].split(' ')[0]) if hint.startswith('...') else None
        assert numbers == list(range(1, 11))

    async def test_empty_file(self, tmp_path: Path) -> None:
        (tmp_path / 'empty.txt').write_text('')
        result = await _unhashed_toolset().read_file('empty.txt', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == '[empty.txt | 0 lines]\n(empty file)\n'

    @pytest.mark.parametrize('offset', [3, 6])
    async def test_offset_past_the_end_is_a_retry(self, tmp_path: Path, offset: int) -> None:
        (tmp_path / 'f.txt').write_text('a\nb\n')
        with pytest.raises(ModelRetry, match=rf'^Offset {offset} exceeds file length \(2 lines\)\.$'):
            await _unhashed_toolset().read_file('f.txt', offset=offset, workspace=LocalWorkspaceBackend(tmp_path))


class TestReadFileBinaryDetection:
    """A null byte in the first 8192 bytes makes `read_file` describe the file instead of numbering its lines."""

    @pytest.mark.parametrize(
        ('data', 'header'),
        [
            pytest.param(b'hello world\n', '[sample.dat | 1 lines]', id='text'),
            pytest.param(b'hello\x00world', '[sample.dat | application/octet-stream | 11 bytes]', id='null-byte'),
            pytest.param(
                b'x' * 8191 + b'\x00',
                '[sample.dat | application/octet-stream | 8192 bytes]',
                id='null-at-last-sampled-byte',
            ),
            pytest.param(b'x' * 8192 + b'\x00', '[sample.dat | 1 lines]', id='null-just-past-sample'),
            pytest.param(b'x' * 9000 + b'\x00', '[sample.dat | 1 lines]', id='null-well-past-sample'),
            pytest.param(b'', '[sample.dat | 0 lines]', id='empty'),
        ],
    )
    async def test_null_byte_in_sample_means_binary(self, tmp_path: Path, data: bytes, header: str) -> None:
        (tmp_path / 'sample.dat').write_bytes(data)
        result = await _unhashed_toolset().read_file('sample.dat', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, str)
        assert result.partition('\n')[0] == header


@pytest.fixture
def fs_root(tmp_path: Path) -> Path:
    (tmp_path / 'hello.txt').write_text('Hello, world!\n')
    (tmp_path / 'multi.txt').write_text('line1\nline2\nline3\nline4\nline5\n')
    (tmp_path / 'subdir').mkdir()
    (tmp_path / 'subdir' / 'nested.py').write_text('print("nested")\n')
    (tmp_path / '.hidden').write_text('secret\n')
    (tmp_path / 'binary.bin').write_bytes(b'\x00\x01\x02\x03')
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'config').write_text('[core]\n')
    (tmp_path / '.env').write_text('SECRET_KEY=abc123\n')
    return tmp_path


@pytest.fixture
def ws(tmp_path: Path) -> LocalWorkspaceBackend:
    """The workspace for direct calls, whose working directory is the root the toolsets here use."""
    return LocalWorkspaceBackend(tmp_path)


@pytest.fixture
def toolset(fs_root: Path) -> FileSystemToolset[None]:
    return FileSystemToolset(
        root_dir=fs_root,
        allowed_patterns=[],
        denied_patterns=[],
        read_only_patterns=['.git/*', '.env', '.env.*'],
        max_read_lines=2000,
        max_list_results=1000,
        max_search_results=1000,
        max_find_results=1000,
    )


def _unhashed_toolset(*, max_image_side: int | None = 1024) -> FileSystemToolset[None]:
    return FileSystemToolset(
        allowed_patterns=[],
        denied_patterns=[],
        max_read_lines=2000,
        max_list_results=1000,
        max_search_results=1000,
        max_find_results=1000,
        content_hashes=False,
        max_image_side=max_image_side,
    )


def _encoded_image(
    size: tuple[int, int], image_format: str = 'PNG', *, noise: bool = False, mode: str = 'RGB'
) -> bytes:
    image = Image.frombytes(mode, size, os.urandom(size[0] * size[1] * 3)) if noise else Image.new(mode, size)
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def _shown_size(content: BinaryContent) -> tuple[int, int]:
    with Image.open(BytesIO(content.data)) as image:
        return image.size


@pytest.fixture
def outside(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory outside every root, holding `secret.txt`."""
    directory = tmp_path_factory.mktemp('outside')
    (directory / 'secret.txt').write_text('escaped!\n')
    return directory


class TestPathSecurity:
    async def test_traversal_with_dotdot(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(PermissionError, match='is outside root_dir'):
            await toolset._resolve_path(await toolset._scope(ws), '../../../etc/passwd')  # pyright: ignore[reportPrivateUsage]

    async def test_traversal_absolute_path(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(PermissionError, match=r'`/etc/passwd` is outside root_dir `.*`; .*Create or clone'):
            await toolset._resolve_path(await toolset._scope(ws), '/etc/passwd')  # pyright: ignore[reportPrivateUsage]

    async def test_traversal_encoded(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(PermissionError, match='is outside root_dir'):
            await toolset._resolve_path(await toolset._scope(ws), 'subdir/../../..')  # pyright: ignore[reportPrivateUsage]

    async def test_symlinked_directory_leading_outside_is_refused(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend, outside: Path
    ) -> None:
        (fs_root / 'escape').symlink_to(outside)
        refusal = r'`escape/secret.txt` leads outside root_dir `.*` through a symlink.*Use a path inside `'
        with pytest.raises(ModelRetry, match=refusal) as refused:
            await toolset.read_file('escape/secret.txt', workspace=ws)
        assert str(outside) not in str(refused.value)
        with pytest.raises(ModelRetry, match='leads outside root_dir'):
            await toolset.write_file('escape/new.txt', 'x', workspace=ws)
        assert not (outside / 'new.txt').exists()

    async def test_symlink_to_outside_fails_closed_when_readlink_is_missing(
        self,
        toolset: FileSystemToolset[None],
        fs_root: Path,
        outside: Path,
        tmp_path_factory: pytest.TempPathFactory,
    ) -> None:
        (fs_root / 'escape').symlink_to(outside)
        path = tools_path(tmp_path_factory.mktemp('bin'), exclude=frozenset({'readlink'}))
        workspace = RunOnlyWorkspaceBackend(LocalWorkspaceBackend(fs_root, env={'PATH': path}))

        with pytest.raises(ToolFailed, match='readlink'):
            await toolset.read_file('escape/secret.txt', workspace=workspace)

    async def test_symlink_to_a_protected_file_is_protected(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'envlink').symlink_to(fs_root / '.env')
        with pytest.raises(ModelRetry, match=r"'.env' is protected"):
            await toolset.write_file('envlink', 'HACKED=1\n', workspace=ws)

    @pytest.mark.parametrize('parent', ['', 'nested/'])
    async def test_harness_metadata_is_read_only_by_default(
        self, fs_root: Path, ws: LocalWorkspaceBackend, parent: str
    ) -> None:
        path = f'{parent}.pydantic-ai-harness/shell/job/status.json'
        status = fs_root / path
        status.parent.mkdir(parents=True)
        status.write_text('{"pid": 1, "exit_code": null}')
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        assert 'exit_code' in await toolset.read_file(path, workspace=ws)
        with pytest.raises(ModelRetry, match='is protected'):
            await toolset.write_file(path, '{}', workspace=ws)
        assert 'null' in status.read_text()

    async def test_root_at_the_filesystem_root_follows_symlinks_anywhere(
        self, fs_root: Path, ws: LocalWorkspaceBackend, outside: Path
    ) -> None:
        (fs_root / 'escape').symlink_to(outside)
        toolset = FileSystem[None](root_dir='/').get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        assert 'escaped!' in await toolset.read_file('escape/secret.txt', workspace=ws)
        assert (await toolset.search_files('escaped', workspace=FilesystemOnlyWorkspace(fs_root))).splitlines()[:2] == [
            '[1 matching line in 1 file]',
            'escape/secret.txt:1:escaped!',
        ]

    async def test_root_at_the_filesystem_root_still_matches_patterns_through_symlinks(
        self, fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'token.secret').write_text('original\n')
        (fs_root / 'alias.txt').symlink_to(fs_root / 'token.secret')
        toolset = FileSystem[None](root_dir='/', denied_patterns=['**/*.secret']).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        with pytest.raises(ModelRetry, match=r"denied by pattern '\*\*/\*.secret'"):
            await toolset.write_file('alias.txt', 'overwritten\n', workspace=ws)
        assert (fs_root / 'token.secret').read_text() == 'original\n'

    async def test_root_at_the_filesystem_root_without_patterns_resolves_no_symlinks(self, fs_root: Path) -> None:
        toolset = FileSystem[None](root_dir='/', read_only_patterns=[]).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = CountingWorkspace(fs_root)
        await toolset.write_file('new.txt', 'x\n', workspace=workspace)
        assert 'x' in await toolset.read_file('new.txt', workspace=workspace)
        assert (await toolset.search_files('^x$', workspace=workspace)).splitlines()[:2] == [
            '[1 matching line in 1 file]',
            'new.txt:1:x',
        ]
        assert (
            workspace.realpath_calls == 0
        )  # command-backed search needs no per-result realpath under an unrestricted root

    async def test_root_at_the_filesystem_root_without_patterns_walks_without_resolving_files(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / 'a.txt').write_text('x\n')
        (tmp_path / 'b.txt').write_text('x\n')
        toolset = FileSystem[None](root_dir='/', read_only_patterns=[]).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = CountingWorkspace(tmp_path)
        # A read-only workspace runs no commands, so the search walks the files itself.
        result = await toolset.search_files('^x$', workspace=ReadOnlyWorkspace(Workspace(workspace)))
        assert result == '[2 matching lines in 2 files]\na.txt:1:x\nb.txt:1:x'
        assert workspace.realpath_calls == 1  # the walk's start directory, and no file it reads

    async def test_symlinked_working_directory_is_the_default_root(self, tmp_path: Path) -> None:
        (tmp_path / 'real').mkdir()
        (tmp_path / 'link').symlink_to(tmp_path / 'real')
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = SymlinkedWorkingDir(tmp_path / 'link')
        await toolset.write_file('a.txt', 'written\n', workspace=workspace)
        assert (tmp_path / 'real' / 'a.txt').read_text() == 'written\n'

    async def test_valid_path_resolves(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        result = (await toolset._resolve_path(await toolset._scope(ws), 'hello.txt'))[0]  # pyright: ignore[reportPrivateUsage]
        assert result == str(fs_root / 'hello.txt')

    async def test_nested_path_resolves(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = (await toolset._resolve_path(await toolset._scope(ws), 'subdir/nested.py'))[0]  # pyright: ignore[reportPrivateUsage]
        assert result.endswith('/subdir/nested.py')


class TestRootDir:
    """`root_dir` is resolved on the run's first file operation, against the run's workspace."""

    @pytest.fixture
    def anyio_backend(self) -> str:
        # Agent.run needs asyncio.
        return 'asyncio'

    async def test_root_above_the_working_directory_reaches_a_sibling(self, tmp_path: Path) -> None:
        (tmp_path / 'project').mkdir()
        (tmp_path / 'shared').mkdir()
        (tmp_path / 'shared' / 'notes.txt').write_text('shared notes\n')
        result = await call_tool(
            [FileSystem[None](root_dir='..')],
            'read_file',
            {'path': '../shared/notes.txt'},
            workspace=LocalWorkspaceBackend(tmp_path / 'project'),
        )
        assert 'shared notes' in result

    @pytest.mark.parametrize('root_dir', ['src', '../elsewhere'])
    def test_relative_root_that_cannot_contain_the_working_directory_is_rejected(self, root_dir: str) -> None:
        with pytest.raises(UserError, match=r'root_dir must contain the working directory.*attach the workspace'):
            FileSystem[None](root_dir=root_dir)

    async def test_relative_root_at_the_working_directory_is_the_default(self, fs_root: Path) -> None:
        capabilities = [FileSystem[None](root_dir='src/..')]
        read = await call_tool(
            capabilities, 'read_file', {'path': 'hello.txt'}, workspace=LocalWorkspaceBackend(fs_root)
        )
        assert 'Hello' in read

    async def test_absolute_root_below_the_working_directory_fails_the_first_file_operation(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / 'src').mkdir()
        capabilities = [FileSystem[None](root_dir=tmp_path / 'src')]
        assert await call_tools(capabilities, [], workspace=LocalWorkspaceBackend(tmp_path)) == []
        with pytest.raises(
            UserError, match=r"The working directory '.*' is outside root_dir '.*/src'.*`LocalWorkspace\('.*/src'\)`"
        ):
            await call_tool(capabilities, 'list_directory', {}, workspace=LocalWorkspaceBackend(tmp_path))

    async def test_root_reached_through_a_symlink_holds_the_working_directory(self, tmp_path: Path) -> None:
        (tmp_path / 'real').mkdir()
        (tmp_path / 'real' / 'a.txt').write_text('through the link\n')
        (tmp_path / 'link').symlink_to(tmp_path / 'real')
        result = await call_tool(
            [FileSystem[None](root_dir=tmp_path / 'link')],
            'read_file',
            {'path': 'a.txt'},
            workspace=SymlinkedWorkingDir(tmp_path / 'link'),
        )
        assert result.endswith('1\tthrough the link\n')

    async def test_the_boundary_is_resolved_once_per_run(self, tmp_path: Path) -> None:
        (tmp_path / 'a.txt').write_text('a\n')
        workspace = CountingWorkspace(tmp_path)
        read: tuple[str, dict[str, object]] = ('read_file', {'path': 'a.txt'})
        await call_tools([FileSystem[None]()], [read, read], workspace=workspace)
        # One ask for the boundary and one for the instructions naming the directory, however many requests follow.
        assert workspace.working_dir_calls == 2

    async def test_direct_calls_resolve_the_boundary_once_per_backend(self, tmp_path: Path) -> None:
        for name in ('first', 'second'):
            (tmp_path / name).mkdir()
            (tmp_path / name / 'a.txt').write_text(f'{name}\n')
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        # An executor joined on exit, so no worker thread still holds the last call when the backends are collected below.
        with ThreadPoolExecutor() as executor, Agent.using_thread_executor(executor):
            first = CountingWorkspace(tmp_path / 'first')
            assert 'first' in await toolset.read_file('a.txt', workspace=first)
            assert 'first' in await toolset.read_file('a.txt', workspace=first)
            # The second call reuses the bounds, resolving only the file it reads.
            assert (first.working_dir_calls, first.realpath_calls) == (1, 3)
            # A second backend, while the first is still alive, resolves its own bounds.
            second = CountingWorkspace(tmp_path / 'second')
            assert 'second' in await toolset.read_file('a.txt', workspace=second)
            assert (second.working_dir_calls, first.working_dir_calls) == (1, 1)
        # The toolset holds no bounds for a backend that is gone.
        del first, second
        gc.collect()
        assert toolset._bounds == {}  # pyright: ignore[reportPrivateUsage]

    async def test_direct_calls_on_a_backend_without_weak_references_resolve_each_time(self, tmp_path: Path) -> None:
        (tmp_path / 'a.txt').write_text('slotted\n')
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        inner = CountingWorkspace(tmp_path)
        workspace = SlottedWorkspace(inner)
        assert (
            await toolset.read_file('a.txt', workspace=workspace)
            == '[a.txt | 1 lines | hash:8139b29ab235]\n     1\tslotted\n'
        )
        assert (
            await toolset.read_file('a.txt', workspace=workspace)
            == '[a.txt | 1 lines | hash:8139b29ab235]\n     1\tslotted\n'
        )
        # Without a weak reference to key a cache, each call resolves the bounds again.
        assert (inner.working_dir_calls, inner.realpath_calls) == (2, 4)

    async def test_each_run_resolves_the_boundary_in_its_own_workspace(self, tmp_path: Path) -> None:
        # One toolset serves every run, so durable execution sees the toolset it registered.
        capability = FileSystem[None]()
        assert capability.get_toolset() is capability.get_toolset()
        for name in ('first', 'second'):
            (tmp_path / name).mkdir()
            (tmp_path / name / 'a.txt').write_text(f'{name}\n')
        first, second = [
            await call_tool(
                [capability], 'read_file', {'path': 'a.txt'}, workspace=LocalWorkspaceBackend(tmp_path / name)
            )
            for name in ('first', 'second')
        ]
        assert first.endswith('1\tfirst\n')
        assert second.endswith('1\tsecond\n')

    async def test_no_workspace_fails_the_run(self) -> None:
        with pytest.raises(UserError, match='`FileSystem` needs a workspace') as error:
            await call_tool([FileSystem[None]()], 'list_directory', {})
        assert "Add `LocalWorkspace('.')`" in str(error.value)

    async def test_no_workspace_on_windows_suggests_windows_workspace(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr('pydantic_ai_harness._workspace.sys', SimpleNamespace(platform='win32'))
        with pytest.raises(UserError) as error:
            await call_tool([FileSystem[None]()], 'list_directory', {})
        assert (
            "Add `WindowsWorkspace('.')` (this machine; `from pydantic_ai.capabilities import WindowsWorkspace`"
            in str(error.value)
        )

    async def test_no_workspace_names_the_one_the_history_continues_in(self, tmp_path: Path) -> None:
        capabilities: list[AbstractCapability[object]] = [LocalWorkspace(tmp_path), FileSystem[object]()]
        first = await Agent(TestModel(call_tools=[]), capabilities=capabilities).run('go')
        agent = Agent(TestModel(call_tools=[]), capabilities=[FileSystem[object]()])
        local = f'local:{tmp_path}'
        with pytest.raises(UserError, match=re.escape(f'history continues in workspace `{local}`')) as error:
            await agent.run('again', message_history=first.all_messages())
        assert f'(such as `LocalWorkspace({str(tmp_path)!r})`)' in str(error.value)

        history: list[ModelMessage] = [
            ModelResponse(parts=[TextPart('done')], workspace_ref=WorkspaceRef(provider='modal', id='sb-1'))
        ]
        with pytest.raises(UserError) as error:
            await agent.run('again', message_history=history)
        assert str(error.value) == (
            '`FileSystem` needs a workspace. The message history continues in workspace `modal:sb-1`; attach the '
            'capability that provides `modal` workspaces (such as `ModalSandbox()`) to continue there, or pass '
            '`workspace=` to the run.'
        )

        history = [
            ModelResponse(parts=[TextPart('done')], workspace_ref=WorkspaceRef(provider='windows', id='C:\\repo'))
        ]
        with pytest.raises(UserError) as error:
            await agent.run('again', message_history=history)
        assert "(such as `WindowsWorkspace('C:\\\\repo')`)" in str(error.value)

        # A provider the harness does not ship names no example capability.
        history = [ModelResponse(parts=[TextPart('done')], workspace_ref=WorkspaceRef(provider='memfs', id='m1'))]
        with pytest.raises(UserError, match=r'provides `memfs` workspaces to continue there'):
            await agent.run('again', message_history=history)

    async def test_unavailable_workspace_names_policy_reason(self) -> None:
        with pytest.raises(UserError, match=r'`FileSystem`.*disabled by policy') as error:
            await call_tool(
                [FileSystem[None]()], 'list_directory', {}, workspace=UnavailableWorkspace('disabled by policy')
            )
        assert 'Add `LocalWorkspace' not in str(error.value)


class TestAccessPatterns:
    async def test_denied_and_read_only_patterns_ignore_case(self, tmp_path: Path) -> None:
        # On a case-insensitive filesystem `PRIVATE/notes.txt` is `private/notes.txt`, and the workspace
        # reports a path in the case it was written, so the patterns have to match either spelling.
        # The access check comes before any I/O, so this holds on a case-sensitive filesystem too.
        toolset = FileSystem[None](denied_patterns=['private']).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        ws = LocalWorkspaceBackend(tmp_path)
        with pytest.raises(ModelRetry, match=r"'PRIVATE/notes\.txt' is denied by pattern 'private'"):
            await toolset.read_file('PRIVATE/notes.txt', workspace=ws)
        with pytest.raises(ModelRetry, match=r"'\.GIT/config' is protected \(matches '\*\*/\.git'\)"):
            await toolset.write_file('.GIT/config', '[core]\n', workspace=ws)
        with pytest.raises(ModelRetry, match=r"'apps/\.Env' is protected \(matches '\*\*/\.env'\)"):
            await toolset.write_file('apps/.Env', 'X=1\n', workspace=ws)
        # Folding turns `ß` into `ss`, which `?` no longer matches, so the original spelling still counts.
        single = FileSystem[None](read_only_patterns=['private/?.txt']).get_toolset()
        assert isinstance(single, FileSystemToolset)
        with pytest.raises(ModelRetry, match=r"'private/ß\.txt' is protected \(matches 'private/\?\.txt'\)"):
            await single.write_file('private/ß.txt', 'X=1\n', workspace=ws)

    async def test_default_read_only_patterns_protect_a_git_file(self, tmp_path: Path) -> None:
        # In a git worktree or submodule `.git` is a file naming the git directory; rewriting it
        # would point git at a config the agent wrote.
        (tmp_path / '.git').write_text('gitdir: ../repo/.git/worktrees/wt\n')
        (tmp_path / 'sub' / '.git').mkdir(parents=True)
        (tmp_path / '.github').mkdir()
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        ws = LocalWorkspaceBackend(tmp_path)
        with pytest.raises(ModelRetry, match=r"'\.git' is protected \(matches '\*\*/\.git'\)"):
            await toolset.write_file('.git', 'gitdir: evil\n', workspace=ws)
        with pytest.raises(ModelRetry, match=r"'sub/\.git/config' is protected"):
            await toolset.write_file('sub/.git/config', '[core]\n', workspace=ws)
        assert 'Wrote' in await toolset.write_file('.github/CODEOWNERS', '* @me\n', workspace=ws)

    async def test_denied_error_names_the_matching_pattern(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'secret.key').write_text('KEY\n')
        (fs_root / 'readme.md').write_text('docs\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.txt', '*.key'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        with pytest.raises(ModelRetry, match=r"^Path 'secret\.key' is denied by pattern '\*\.key'\.$"):
            await ts.read_file('secret.key', workspace=ws)
        assert 'docs' in await ts.read_file('readme.md', workspace=ws)

    async def test_protected_pattern_allows_reads_but_blocks_writes(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        assert '[core]' in await toolset.read_file('.git/config', workspace=ws)
        with pytest.raises(ModelRetry, match=r"^Path '\.git/config' is protected \(matches '\.git/\*'\)\.$"):
            await toolset.write_file('.git/config', '[core]\nhooksPath = evil\n', workspace=ws)

    async def test_no_patterns_allows_reads_and_writes(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'Hello, world!' in await ts.read_file('hello.txt', workspace=ws)
        assert 'Wrote' in await ts.write_file('hello.txt', 'rewritten\n', workspace=ws)

    async def test_protected_path_reads_but_rejects_writes(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'keys.pem').write_text('PRIVATE\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=['*.pem'],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'PRIVATE' in await ts.read_file('keys.pem', workspace=ws)
        with pytest.raises(ModelRetry, match='protected'):
            await ts.write_file('keys.pem', 'HACKED\n', workspace=ws)

    async def test_denied_pattern_rejects_reads(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'creds.secret').write_text('hunter2\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'Hello, world!' in await ts.read_file('hello.txt', workspace=ws)
        with pytest.raises(ModelRetry, match='denied by pattern'):
            await ts.read_file('creds.secret', workspace=ws)

    async def test_allowed_patterns_reject_non_matching_reads(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'main.py').write_text('print("hi")\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=['*.py'],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'print' in await ts.read_file('main.py', workspace=ws)
        with pytest.raises(ModelRetry, match='does not match any allowed'):
            await ts.read_file('hello.txt', workspace=ws)


class TestReadFile:
    async def test_read_basic(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.read_file('hello.txt', workspace=ws)
        assert 'Hello, world!' in result
        assert 'hash:' in result
        assert '1 lines' in result

    async def test_read_with_offset(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.read_file('multi.txt', offset=3, workspace=ws)
        assert '     3\tline3' in result
        assert 'line2' not in result

    @pytest.mark.parametrize(('offset', 'limit'), [(-1, None), (1, 0), (1, -1)])
    async def test_read_rejects_invalid_window(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend, offset: int, limit: int | None
    ) -> None:
        with pytest.raises(ModelRetry, match=r'offset|limit'):
            await toolset.read_file('multi.txt', offset=offset, limit=limit, workspace=ws)

    async def test_read_rejects_zero_offset_with_the_new_counting(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match=r'^offset counts lines from 1; use offset=1 for the first line\.$'):
            await toolset.read_file('multi.txt', offset=0, workspace=ws)

    async def test_read_with_limit(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.read_file('multi.txt', limit=2, workspace=ws)
        assert 'line1' in result
        assert 'line2' in result
        assert '... (3 more lines' in result

    async def test_read_directory_returns_plain_result(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        assert await toolset.read_file('subdir', workspace=ws) == 'Path not found: subdir'

    async def test_read_missing_returns_plain_result(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        assert await toolset.read_file('nonexistent.txt', workspace=ws) == 'Path not found: nonexistent.txt'

    async def test_read_binary_file(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.read_file('binary.bin', workspace=ws)
        content_hash = hashlib.sha256(b'\x00\x01\x02\x03').hexdigest()[:12]
        assert result == (
            f'[binary.bin | application/octet-stream | 4 bytes | hash:{content_hash}]\n'
            'Binary file; the first bytes in hex:\n'
            '00000000  00 01 02 03\n'
        )

    async def test_read_binary_file_previews_only_the_first_bytes(self, tmp_path: Path) -> None:
        (tmp_path / 'data.zip').write_bytes(bytes(range(100)))
        toolset = _unhashed_toolset()
        result = await toolset.read_file('data.zip', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            '[data.zip | application/zip | 100 bytes]\n'
            'Binary file; the first bytes in hex:\n'
            '00000000  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f\n'
            '00000010  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f\n'
            '00000020  20 21 22 23 24 25 26 27 28 29 2a 2b 2c 2d 2e 2f\n'
            '00000030  30 31 32 33 34 35 36 37 38 39 3a 3b 3c 3d 3e 3f\n'
            '... (36 more bytes)\n'
        )

    async def test_read_binary_file_preview_fits_max_read_chars(self, tmp_path: Path) -> None:
        (tmp_path / 'data.zip').write_bytes(bytes(range(100)))
        toolset = FileSystemToolset[None](
            allowed_patterns=[],
            denied_patterns=[],
            max_read_lines=2000,
            max_read_chars=400,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
            content_hashes=False,
        )
        result = await toolset.read_file('data.zip', workspace=LocalWorkspaceBackend(tmp_path))
        # 400 characters, less the header, the intro and the reserved notice, leave room for two rows.
        assert result == (
            '[data.zip | application/zip | 100 bytes]\n'
            'Binary file; the first bytes in hex:\n'
            '00000000  00 01 02 03 04 05 06 07 08 09 0a 0b 0c 0d 0e 0f\n'
            '00000010  10 11 12 13 14 15 16 17 18 19 1a 1b 1c 1d 1e 1f\n'
            '... (68 more bytes)\n'
        )

    @pytest.mark.parametrize(
        ('data', 'media_type'),
        [
            (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR', 'image/png'),
            (b'\xff\xd8\xff\xe0\x00\x10JFIF', 'image/jpeg'),
            (b'GIF89a\x01\x00\x01\x00', 'image/gif'),
            (b'RIFF\x24\x00\x00\x00WEBPVP8 ', 'image/webp'),
            # A PDF often has no null byte near the start, so it is recognized by its signature, not as binary.
            (b'%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n', 'application/pdf'),
            (b'\x00\x00\x00\x18ftypisom', 'video/mp4'),
            (b'\x00\x00\x00\x14ftypqt  ', 'video/quicktime'),
            (b'\x00\x00\x00\x14ftyp3gp4', 'video/3gpp'),
            (b'\x1a\x45\xdf\xa3\x9fB\x86\x81\x01B\x82\x84webm', 'video/webm'),
            (b'FLV\x01\x05\x00', 'video/x-flv'),
            (b'\x00\x00\x01\xba\x44\x00', 'video/mpeg'),
            (bytes.fromhex('3026b2758e66cf11a6d900aa0062ce6c'), 'video/x-ms-wmv'),
        ],
    )
    async def test_read_a_file_the_model_can_be_sent_returns_the_file(
        self, tmp_path: Path, data: bytes, media_type: str
    ) -> None:
        # The bytes decide the media type, not the extension.
        (tmp_path / 'upload.bin').write_bytes(data)
        toolset = _unhashed_toolset()
        result = await toolset.read_file('upload.bin', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == [
            f'[upload.bin | {media_type} | {len(data)} bytes]\n',
            BinaryContent(data=data, media_type=media_type),
        ]

    @pytest.mark.parametrize(
        'data',
        [
            pytest.param(b'\x1a\x45\xdf\xa3\x9fB\x82\x88matroska\x00\x00', id='matroska'),
            pytest.param(b'\x00\x00\x00\x20ftypM4A \x00\x00', id='m4a'),
            pytest.param(b'\x00\x00\x00\x18ftypheic\x00\x00', id='heic'),
            pytest.param(b'\x00\x00\x00\x1cftypavif\x00\x00', id='avif'),
            pytest.param(b'fLaC\x00\x00\x00\x22', id='flac'),
            pytest.param(b'PK\x03\x04\x14\x00\x00\x00', id='office'),
        ],
    )
    async def test_a_format_that_stays_described(self, tmp_path: Path, data: bytes) -> None:
        """Local byte sniffing with no model request, so a unit test: a recording would add nothing."""
        # Only video `ftyp` brands on the allowlist and WebM's EBML DocType are sent as files, so Matroska and
        # the M4A, HEIC and AVIF `ftyp` brands are described. Audio and Office documents aren't sniffed at all:
        # some models whose profile admits the kind reject them, so FLAC and a ZIP guard that deferral.
        (tmp_path / 'clip').write_bytes(data)
        result = await _unhashed_toolset().read_file('clip', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, str)
        assert 'Binary file; the first bytes in hex:' in result

    @pytest.mark.parametrize('text', ['RIFF notes, not a WEBP.\n', '%PDF is a prefix.\n'])
    async def test_text_that_starts_like_a_signature_is_read_as_text(self, tmp_path: Path, text: str) -> None:
        """Local byte sniffing with no model request, so a unit test: a recording would add nothing."""
        (tmp_path / 'notes.md').write_text(text)
        result = await _unhashed_toolset().read_file('notes.md', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == f'[notes.md | 1 lines]\n     1\t{text}'

    async def test_read_oversized_image_is_described(self, tmp_path: Path) -> None:
        (tmp_path / 'big.png').write_bytes(b'\x89PNG\r\n\x1a\n' + bytes(5_000_000))
        toolset = _unhashed_toolset()
        result = await toolset.read_file('big.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == '[big.png | image/png | 5000008 bytes]\nToo large to view: the limit is 5000000 bytes.\n'

    async def test_max_media_bytes_sets_the_limit(self, tmp_path: Path) -> None:
        """Local byte sniffing with no model request, so a unit test: a recording would add nothing."""
        png = b'\x89PNG\r\n\x1a\n' + bytes(8)
        (tmp_path / 'fits.png').write_bytes(png)
        (tmp_path / 'over.png').write_bytes(png + b'\x00')
        toolset = FileSystem(max_media_bytes=16, content_hashes=False).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = LocalWorkspaceBackend(tmp_path)
        assert await toolset.read_file('fits.png', workspace=workspace) == [
            '[fits.png | image/png | 16 bytes]\n',
            BinaryContent(data=png, media_type='image/png'),
        ]
        assert await toolset.read_file('over.png', workspace=workspace) == (
            '[over.png | image/png | 17 bytes]\nToo large to view: the limit is 16 bytes.\n'
        )

    @pytest.mark.parametrize(
        ('image_format', 'media_type', 'size', 'shown'),
        [
            ('PNG', 'image/png', (3000, 2000), (1024, 683)),
            ('JPEG', 'image/jpeg', (500, 2000), (256, 1024)),
            ('GIF', 'image/gif', (1200, 800), (1024, 683)),
            ('WEBP', 'image/webp', (1100, 1100), (1024, 1024)),
        ],
    )
    async def test_read_large_image_is_downscaled_in_its_own_format(
        self,
        tmp_path: Path,
        image_format: str,
        media_type: str,
        size: tuple[int, int],
        shown: tuple[int, int],
    ) -> None:
        raw = _encoded_image(size, image_format)
        (tmp_path / 'photo').write_bytes(raw)
        result = await _unhashed_toolset().read_file('photo', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, list)
        header, content = result
        assert header == (
            f'[photo | {media_type} | {len(raw)} bytes]\n'
            f'Shown downscaled from {size[0]}x{size[1]} to {shown[0]}x{shown[1]} pixels.\n'
        )
        assert isinstance(content, BinaryContent)
        assert content.media_type == media_type
        with Image.open(BytesIO(content.data)) as image:
            assert (image.format, image.size) == (image_format, shown)

    async def test_read_image_is_downscaled_as_it_is_displayed(self, tmp_path: Path) -> None:
        output = BytesIO()
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 degrees to display.
        Image.new('RGB', (3000, 2000)).save(output, format='JPEG', exif=exif)
        (tmp_path / 'photo.jpg').write_bytes(output.getvalue())
        result = await _unhashed_toolset().read_file('photo.jpg', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, list)
        header, content = result
        assert isinstance(header, str)
        assert header.endswith('Shown downscaled from 2000x3000 to 683x1024 pixels.\n')
        assert isinstance(content, BinaryContent)
        assert _shown_size(content) == (683, 1024)

    async def test_read_image_that_fits_is_returned_unchanged(self, tmp_path: Path) -> None:
        raw = _encoded_image((1024, 600))
        (tmp_path / 'small.png').write_bytes(raw)
        result = await _unhashed_toolset().read_file('small.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == [f'[small.png | image/png | {len(raw)} bytes]\n', BinaryContent(raw, media_type='image/png')]

    async def test_read_image_over_the_byte_limit_is_downscaled_under_it(self, tmp_path: Path) -> None:
        raw = _encoded_image((1500, 1200), noise=True)
        assert len(raw) > 5_000_000
        (tmp_path / 'noise.png').write_bytes(raw)
        result = await _unhashed_toolset().read_file('noise.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, list)
        assert isinstance(result[1], BinaryContent)
        assert len(result[1].data) <= 5_000_000
        assert _shown_size(result[1]) == (1024, 819)

    async def test_read_image_downscaled_but_still_over_the_byte_limit_is_described(self, tmp_path: Path) -> None:
        raw = _encoded_image((2000, 1600), noise=True)
        (tmp_path / 'noise.png').write_bytes(raw)
        toolset = _unhashed_toolset(max_image_side=1900)
        result = await toolset.read_file('noise.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            f'[noise.png | image/png | {len(raw)} bytes]\n'
            'Shown downscaled from 2000x1600 to 1900x1520 pixels.\n'
            'Too large to view: the limit is 5000000 bytes.\n'
        )

    async def test_read_tall_jpeg_is_decoded_at_a_reduced_scale(self, tmp_path: Path) -> None:
        # A full-page screenshot: its short side is under the target, but the scale follows the long side.
        raw = _encoded_image((1000, 26000), 'JPEG', mode='L')
        (tmp_path / 'page.jpg').write_bytes(raw)
        result = await _unhashed_toolset().read_file('page.jpg', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, list)
        header, content = result
        assert header == (
            f'[page.jpg | image/jpeg | {len(raw)} bytes]\nShown downscaled from 1000x26000 to 39x1024 pixels.\n'
        )
        assert isinstance(content, BinaryContent)
        assert _shown_size(content) == (39, 1024)

    async def test_read_image_too_large_to_decode_is_described(self, tmp_path: Path) -> None:
        # 30 megapixels in a small file: decoding it to downscale would take far more memory than the file.
        raw = _encoded_image((6000, 5000), mode='1')
        (tmp_path / 'huge.png').write_bytes(raw)
        result = await _unhashed_toolset().read_file('huge.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            f'[huge.png | image/png | {len(raw)} bytes]\n'
            'Too large to view: 6000x5000 pixels is over the 25,000,000-pixel limit for downscaling.\n'
        )

    async def test_read_progressive_jpeg_too_large_to_decode_is_described(self, tmp_path: Path) -> None:
        # A progressive JPEG holds full-size coefficients even when decoded at a reduced scale.
        output = BytesIO()
        Image.new('L', (6000, 5000)).save(output, format='JPEG', progressive=True)
        (tmp_path / 'photo.jpg').write_bytes(output.getvalue())
        result = await _unhashed_toolset().read_file('photo.jpg', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, str)
        assert result.endswith(
            'Too large to view: 6000x5000 pixels is over the 25,000,000-pixel limit for downscaling.\n'
        )

    async def test_read_image_pillow_warns_about_is_described_where_warnings_are_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Between `MAX_IMAGE_PIXELS` and twice it, Pillow only warns; this suite turns warnings into errors.
        raw = _encoded_image((3000, 2000))
        (tmp_path / 'big.png').write_bytes(raw)
        monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 4_000_000)
        result = await _unhashed_toolset().read_file('big.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            f'[big.png | image/png | {len(raw)} bytes]\n'
            'Too large to view: Pillow refused to decode it as a possible decompression bomb.\n'
        )

    async def test_read_image_pillow_refuses_as_a_bomb_is_described(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _encoded_image((3000, 2000))
        (tmp_path / 'big.png').write_bytes(raw)
        monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 1000)
        result = await _unhashed_toolset().read_file('big.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == (
            f'[big.png | image/png | {len(raw)} bytes]\n'
            'Too large to view: Pillow refused to decode it as a possible decompression bomb.\n'
        )

    async def test_read_large_jpeg_is_decoded_at_a_reduced_scale(self, tmp_path: Path) -> None:
        # Over the decode limit at full size, but a JPEG decodes at 1/4 scale here, under it.
        raw = _encoded_image((6000, 5000), 'JPEG', mode='L')
        (tmp_path / 'photo.jpg').write_bytes(raw)
        result = await _unhashed_toolset().read_file('photo.jpg', workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, list)
        header, content = result
        assert header == (
            f'[photo.jpg | image/jpeg | {len(raw)} bytes]\nShown downscaled from 6000x5000 to 1024x853 pixels.\n'
        )
        assert isinstance(content, BinaryContent)
        assert _shown_size(content) == (1024, 853)

    def test_max_image_side_without_pillow_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, 'PIL', None)
        with pytest.raises(ImportError, match=r'needs Pillow: install `pydantic-ai-harness\[coder\]`'):
            _unhashed_toolset()
        with pytest.raises(ImportError, match='needs Pillow'):
            FileSystem(max_image_side=1024)
        assert _unhashed_toolset(max_image_side=None) is not None

    async def test_read_image_without_max_image_side_is_returned_unchanged(self, tmp_path: Path) -> None:
        raw = _encoded_image((3000, 2000))
        (tmp_path / 'big.png').write_bytes(raw)
        toolset = _unhashed_toolset(max_image_side=None)
        result = await toolset.read_file('big.png', workspace=LocalWorkspaceBackend(tmp_path))
        assert result == [f'[big.png | image/png | {len(raw)} bytes]\n', BinaryContent(raw, media_type='image/png')]

    async def test_limit_is_capped_by_max_read_lines(self, tmp_path: Path) -> None:
        (tmp_path / 'big.txt').write_text(''.join(f'line {number}\n' for number in range(50)))
        toolset = FileSystemToolset(
            allowed_patterns=[],
            denied_patterns=[],
            max_read_lines=10,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
            content_hashes=False,
        )
        result = await toolset.read_file('big.txt', limit=1000, workspace=LocalWorkspaceBackend(tmp_path))
        assert isinstance(result, str)
        assert result.splitlines()[-2:] == ['    10\tline 9', '... (40 more lines. Use offset=11 to continue reading.)']

    async def test_lines_are_split_on_line_feeds_only(self, tmp_path: Path) -> None:
        # `rg` and `grep` number lines by line feeds alone, so `read_file` must too, or a model
        # paging by the line number a search reported lands on the wrong line.
        (tmp_path / 'feed.c').write_text('a = 1;\n\x0c b = 2;\x1c\u2028c\nneedle = 3;\n', encoding='utf-8')
        toolset = _unhashed_toolset()
        ws = LocalWorkspaceBackend(tmp_path)
        assert await toolset.read_file('feed.c', offset=3, workspace=ws) == '[feed.c | 3 lines]\n     3\tneedle = 3;\n'
        walked = await toolset.search_files('needle', workspace=ReadOnlyWorkspace(Workspace(ws)))
        assert walked == '[1 matching line in 1 file]\nfeed.c:3:needle = 3;'
        assert 'lines: 3' in await toolset.file_info('feed.c', workspace=ws)

    async def test_window_deep_into_a_file(self, tmp_path: Path) -> None:
        # About 30 KB of short lines, so the offset lies several 4 KiB blocks into the file.
        (tmp_path / 'long.txt').write_bytes(''.join(f'line {i}\n' for i in range(3000)).encode())
        result = await _unhashed_toolset().read_file(
            'long.txt', offset=2501, limit=2, workspace=LocalWorkspaceBackend(tmp_path)
        )
        assert result == (
            '[long.txt | 3000 lines]\n  2501\tline 2500\n  2502\tline 2501\n'
            '... (498 more lines. Use offset=2503 to continue reading.)\n'
        )

    async def test_crlf_lines_match_without_their_carriage_return(self, tmp_path: Path) -> None:
        (tmp_path / 'dos.txt').write_bytes(b'first\r\nneedle\r\n')
        walked = await _unhashed_toolset().search_files(
            'needle$', workspace=ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
        )
        assert walked == '[1 matching line in 1 file]\ndos.txt:2:needle'

    async def test_oversized_file_is_described_without_reading_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_READ_FILE_BYTES', 10)
        (tmp_path / 'huge.log').write_text('x' * 11)
        (tmp_path / 'small.txt').write_text('x' * 10)
        toolset = _unhashed_toolset()
        unreadable = FailingWorkspace(tmp_path, {'read_bytes': AssertionError('the file was read')}, where='huge.log')
        assert await toolset.read_file('huge.log', workspace=unreadable) == (
            '[huge.log | 11 bytes]\nToo large to read: the limit is 10 bytes. Find the lines you need with a search '
            'tool, or read a byte range with a shell tool if you have one.\n'
        )
        assert (await toolset.file_info('huge.log', workspace=unreadable)).splitlines() == [
            'path: huge.log',
            'type: file',
            'size: 11 bytes',
            'contents: not read (over 10 bytes)',
        ]
        assert (
            await toolset.read_file('small.txt', workspace=unreadable) == '[small.txt | 1 lines]\n     1\txxxxxxxxxx\n'
        )

    async def test_oversized_file_without_a_reported_size_is_described(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Without a size from `stat`, the file has to be read to be measured, but it is still not shown.
        monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_READ_FILE_BYTES', 10)
        (tmp_path / 'huge.log').write_text('x' * 11)

        class SizelessWorkspace(LocalWorkspaceBackend):
            async def stat(self, path: str) -> FileEntry:
                return replace(await super().stat(path), size=None)

        assert await _unhashed_toolset().read_file('huge.log', workspace=SizelessWorkspace(tmp_path)) == (
            '[huge.log | 11 bytes]\nToo large to read: the limit is 10 bytes. Find the lines you need with a search '
            'tool, or read a byte range with a shell tool if you have one.\n'
        )

    @pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='needs FIFOs')
    async def test_special_file_is_a_retry(self, tmp_path: Path) -> None:
        os.mkfifo(tmp_path / 'pipe')
        toolset = _unhashed_toolset()
        ws = LocalWorkspaceBackend(tmp_path)
        with pytest.raises(ModelRetry, match=r'^The path is not a regular file') as error:
            await toolset.read_file('pipe', workspace=ws)
        _assert_no_host_root(str(error.value), tmp_path)
        with pytest.raises(ModelRetry, match=r'^The path is not a regular file'):
            await toolset.write_file('pipe', 'x', workspace=ws)

    @pytest.mark.skipif(not hasattr(socket, 'AF_UNIX') or os.name == 'nt', reason='needs Unix sockets')
    async def test_socket_is_a_retry(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # Opening a socket fails with an errno of its own before core checks the file type.
        monkeypatch.chdir(tmp_path)  # A relative name keeps the socket path within the length limit.
        with socket.socket(socket.AF_UNIX) as server:
            server.bind('sock')
            toolset = _unhashed_toolset()
            ws = LocalWorkspaceBackend(tmp_path)
            for read in (toolset.read_file, toolset.file_info):
                with pytest.raises(ModelRetry, match=r'^The path is not a regular file') as error:
                    await read('sock', workspace=ws)
                _assert_no_host_root(str(error.value), tmp_path)

    async def test_read_traversal_blocked(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry):
            await toolset.read_file('../../../etc/passwd', workspace=ws)


class TestWriteFile:
    @pytest.mark.parametrize(
        'path',
        [
            '.env',
            '.env.local',
            '.git/config',
            'server.pem',
            'deploy.key',
            'secrets.yaml',
            'apps/api/.env',
            'apps/.env.local',
            'sub/.git/config',
            'certs/server.pem',
            'config/deploy.key',
            'config/secrets.yaml',
        ],
    )
    async def test_default_patterns_protect_files_at_any_depth(
        self, fs_root: Path, ws: LocalWorkspaceBackend, path: str
    ) -> None:
        target = fs_root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('original\n')
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)

        assert 'original' in await toolset.read_file(path, workspace=ws)
        with pytest.raises(ModelRetry, match='protected'):
            await toolset.write_file(path, 'overwritten\n', workspace=ws)
        assert target.read_text() == 'original\n'

    @pytest.mark.parametrize('path', ['apps/env.example', 'apps/api/prod.env', 'docs/git/config.md'])
    async def test_default_patterns_leave_lookalikes_writable(
        self, fs_root: Path, ws: LocalWorkspaceBackend, path: str
    ) -> None:
        (fs_root / path).parent.mkdir(parents=True, exist_ok=True)
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)

        assert 'Wrote' in await toolset.write_file(path, 'content\n', workspace=ws)

    async def test_write_new_file(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        content = 'h\N{LATIN SMALL LETTER E WITH ACUTE}llo\r\nnew content\n'
        control = fs_root / 'control.txt'
        control.write_text(content, encoding='utf-8')

        result = await toolset.write_file('new.txt', content, workspace=ws)
        assert 'Wrote' in result
        target = fs_root / 'new.txt'
        assert target.read_bytes() == control.read_bytes()
        assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(control.stat().st_mode)

    async def test_write_existing_directory_retries(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match="Path 'subdir' exists and is not a regular file"):
            await toolset.write_file('subdir', 'content', workspace=ws)

    async def test_write_missing_parent_does_not_suggest_unregistered_tool(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry) as error:
            await toolset.write_file('missing/file.txt', 'hello', workspace=ws)
        assert 'create_directory' not in str(error.value)
        assert 'parent directory' in str(error.value).lower()

    async def test_write_nonexistent_parent_raises(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match="Parent directory 'deep/nested' does not exist"):
            await toolset.write_file('deep/nested/file.txt', 'deep\n', workspace=ws)

    async def test_write_overwrite(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        await toolset.write_file('hello.txt', 'overwritten\n', workspace=ws)
        assert (fs_root / 'hello.txt').read_text() == 'overwritten\n'

    @pytest.mark.skipif(os.name == 'nt', reason='POSIX mode bits are required.')
    async def test_write_overwrite_preserves_permissions(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        target = fs_root / 'hello.txt'
        target.chmod(0o640)
        await toolset.write_file('hello.txt', 'overwritten\n', workspace=ws)
        assert stat.S_IMODE(target.stat().st_mode) == 0o640

    async def test_write_through_internal_symlink(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        link = fs_root / 'link.txt'
        link.symlink_to('hello.txt')
        await toolset.write_file('link.txt', 'through link\n', workspace=ws)
        assert link.is_symlink()
        assert (fs_root / 'hello.txt').read_text() == 'through link\n'

    async def test_write_conflict_detection(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # Get current hash
        current_hash = _hash((fs_root / 'hello.txt').read_text())

        # Write with correct hash succeeds
        await toolset.write_file('hello.txt', 'updated\n', expected_hash=current_hash, workspace=ws)
        assert (fs_root / 'hello.txt').read_text() == 'updated\n'

    async def test_write_conflict_rejection(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='Conflict'):
            await toolset.write_file('hello.txt', 'bad\n', expected_hash='wrong_hash_x', workspace=ws)

    async def test_write_protected_blocked(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='protected'):
            await toolset.write_file('.env', 'HACKED=true\n', workspace=ws)

    async def test_write_returns_hash(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.write_file('hashed.txt', 'content\n', workspace=ws)
        assert 'hash:' in result


class TestEditFile:
    async def test_edit_basic(self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        result = await toolset.edit_file('hello.txt', 'Hello, world!', 'Hello, universe!', workspace=ws)
        assert 'Edited' in result
        assert (fs_root / 'hello.txt').read_text() == 'Hello, universe!\n'

    async def test_edit_not_found_text(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='old_text not found'):
            await toolset.edit_file('hello.txt', 'NONEXISTENT', 'replacement', workspace=ws)

    async def test_edit_ambiguous_match(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'repeat.txt').write_text('foo bar foo\n')
        with pytest.raises(ModelRetry, match='found 2 times'):
            await toolset.edit_file('repeat.txt', 'foo', 'baz', workspace=ws)

    async def test_edit_missing_file(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='File not found'):
            await toolset.edit_file('ghost.txt', 'x', 'y', workspace=ws)

    async def test_edit_conflict_detection(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        current_hash = _hash((fs_root / 'hello.txt').read_text())
        result = await toolset.edit_file('hello.txt', 'Hello', 'Hi', expected_hash=current_hash, workspace=ws)
        assert 'hash:' in result

    async def test_edit_conflict_rejection(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='Conflict'):
            await toolset.edit_file('hello.txt', 'Hello', 'Hi', expected_hash='stale_hash_', workspace=ws)

    async def test_edit_protected_blocked(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='protected'):
            await toolset.edit_file('.env', 'SECRET', 'HACKED', workspace=ws)

    async def test_edit_returns_new_hash(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.edit_file('hello.txt', 'Hello, world!', 'Goodbye!', workspace=ws)
        assert 'hash:' in result


class HeldWriteWorkspace:
    """In-memory storage whose first write to `held` waits for `release`, after that call has read and checked the file.

    Every operation is a plain checkpoint, with no worker thread, so `wait_all_tasks_blocked` sees
    exactly where each call has stopped. `links` maps a symlink's path to its target's.
    """

    def __init__(self, files: dict[str, bytes], *, held: str, links: dict[str, str] | None = None) -> None:
        self.files = files
        self.held = held
        self.links = links or {}
        self.writing = anyio.Event()
        self.release = anyio.Event()

    @property
    def ref(self) -> WorkspaceRef | None:
        return None  # pragma: no cover

    async def working_dir(self) -> str:
        return '/work'

    async def realpath(self, path: str) -> str:
        await anyio.lowlevel.checkpoint()
        return self.links.get(path, path)

    async def read_bytes(self, path: str) -> bytes:
        await anyio.lowlevel.checkpoint()
        return self.files[self.links.get(path, path)]

    async def write_bytes(self, path: str, data: bytes) -> None:
        if path == self.held and not self.writing.is_set():
            self.writing.set()
            await self.release.wait()
        await anyio.lowlevel.checkpoint()
        self.files[self.links.get(path, path)] = data

    async def stat(self, path: str) -> FileEntry:
        await anyio.lowlevel.checkpoint()
        path = self.links.get(path, path)
        if path in self.files:
            return FileEntry(name=posixpath.basename(path), path=path, is_dir=False, size=len(self.files[path]))
        if path == '/work':
            return FileEntry(name='work', path=path, is_dir=True, size=None)
        raise FileNotFoundError(path)  # pragma: no cover

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        raise NotImplementedError  # pragma: no cover

    async def make_dir(self, path: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def remove(self, path: str) -> None:
        raise NotImplementedError  # pragma: no cover

    async def exists(self, path: str) -> bool:
        raise NotImplementedError  # pragma: no cover


class TestConcurrentChanges:
    """Calls changing one file take turns, so none is computed from content another is about to replace."""

    @pytest.mark.parametrize(
        ('files', 'calls', 'expected'),
        [
            pytest.param(
                {},
                [
                    ToolCallPart('create_directory', {'path': 'pkg/sub'}),
                    ToolCallPart('write_file', {'path': 'pkg/sub/a.py', 'content': 'import old\n'}),
                ],
                {'pkg/sub/a.py': 'import old\n'},
                id='write-into-new-directory',
            ),
            pytest.param(
                {},
                [
                    ToolCallPart('write_file', {'path': 'a.py', 'content': 'import old\n'}),
                    ToolCallPart('edit_file', {'path': 'a.py', 'old_text': 'old', 'new_text': 'new'}),
                ],
                {'a.py': 'import new\n'},
                id='edit-new-file',
            ),
            pytest.param(
                {'pkg/sub/a.py': 'import old\n'},
                [
                    ToolCallPart('edit_file', {'path': 'pkg/sub/a.py', 'old_text': 'old', 'new_text': 'new'}),
                    ToolCallPart('edit_file', {'path': 'pkg/sub/a.py', 'old_text': 'new', 'new_text': 'newer'}),
                ],
                {'pkg/sub/a.py': 'import newer\n'},
                id='edit-edited-text',
            ),
        ],
    )
    async def test_changes_in_one_response_run_in_order(
        self, tmp_path: Path, files: dict[str, str], calls: list[ToolCallPart], expected: dict[str, str]
    ) -> None:
        """Each change depends on the one sent before it in the same response.

        Uses `content_hashes=False` because the edit cases reproduce the race far more often without hashes. Keep it
        unhashed so this test still guards `sequential` for edits.
        """
        for path, content in files.items():
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text(content)

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) > 1:
                return ModelResponse(parts=[TextPart('done')])
            return ModelResponse(parts=calls)

        agent = Agent(
            FunctionModel(respond),
            capabilities=[LocalWorkspace(tmp_path), FileSystem[object](content_hashes=False)],
        )
        messages = (await agent.run('change the file')).all_messages()

        returns = [part for message in messages for part in message.parts if isinstance(part, ToolReturnPart)]
        assert [part.tool_name for part in returns] == [call.tool_name for call in calls]
        assert {path: (tmp_path / path).read_text() for path in expected} == expected

    async def test_edits_through_a_symlink_and_its_target_take_turns(self) -> None:
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = HeldWriteWorkspace(
            {'/work/a.py': b'import old\nold()\n'}, held='/work/a.py', links={'/work/alias.py': '/work/a.py'}
        )

        async with anyio.create_task_group() as tg:
            tg.start_soon(partial(toolset.edit_file, 'a.py', 'import old', 'import new', workspace=workspace))
            await workspace.writing.wait()
            tg.start_soon(partial(toolset.edit_file, 'alias.py', 'old()', 'new()', workspace=workspace))
            # The edit through the link either finishes or waits its turn before the held edit goes ahead.
            await anyio.wait_all_tasks_blocked()
            workspace.release.set()

        assert workspace.files['/work/a.py'] == b'import new\nnew()\n'

    async def test_write_checked_against_a_hash_waits_for_a_pending_edit(self) -> None:
        """A write's `expected_hash` is checked after a pending edit lands, so it reports the conflict."""
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = HeldWriteWorkspace({'/work/a.py': b'import old\n'}, held='/work/a.py')
        original_hash = _hash('import old\n')

        async def write() -> None:
            with pytest.raises(ModelRetry, match='Conflict'):
                await toolset.write_file('a.py', 'rewritten\n', expected_hash=original_hash, workspace=workspace)

        async with anyio.create_task_group() as tg:
            tg.start_soon(partial(toolset.edit_file, 'a.py', 'old', 'new', workspace=workspace))
            await workspace.writing.wait()
            tg.start_soon(write)
            # The write either finishes or waits its turn before the held edit goes ahead.
            await anyio.wait_all_tasks_blocked()
            workspace.release.set()

        assert workspace.files['/work/a.py'] == b'import new\n'


class TestContentHashNewlineAgreement:
    """`read_file`, `write_file`, and `edit_file` hashes must agree on `\\r\\n` files.

    Before the #821 fix, `edit_file` and `write_file` hashed a
    universal-newline-translated view while `read_file` hashed the raw bytes
    decoded without translation, so the optimistic-concurrency handshake
    rejected CRLF files that had not changed. All tools now hash the same
    canonical bytes-on-disk view.
    """

    async def test_crlf_read_edit_round_trip_hashes_agree(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'crlf.txt').write_bytes(b'line one\r\nline two\r\n')
        read_hash = _reported_hash(await toolset.read_file('crlf.txt', workspace=ws))

        edit_result = await toolset.edit_file('crlf.txt', 'line one', 'line ONE', expected_hash=read_hash, workspace=ws)
        edit_hash = _reported_hash(edit_result)

        assert _reported_hash(await toolset.read_file('crlf.txt', workspace=ws)) == edit_hash
        assert (fs_root / 'crlf.txt').read_bytes() == b'line ONE\r\nline two\r\n'

    async def test_crlf_edit_preserves_carriage_returns(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """Editing a CRLF file keeps `\\r\\n` byte-for-byte instead of writing `\\r\\r\\n` on Windows."""
        (fs_root / 'crlf.txt').write_bytes(b'a\r\nb\r\n')
        await toolset.edit_file('crlf.txt', 'a', 'A', workspace=ws)
        assert (fs_root / 'crlf.txt').read_bytes() == b'A\r\nb\r\n'

    async def test_crlf_write_hash_matches_read_and_file_info(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        content = 'alpha\r\nbeta\r\n'
        write_hash = _reported_hash(await toolset.write_file('crlf-new.txt', content, workspace=ws))
        assert write_hash == _hash(content)

        read_result = await toolset.read_file('crlf-new.txt', workspace=ws)
        assert _reported_hash(read_result) == write_hash

        info = await toolset.file_info('crlf-new.txt', workspace=ws)
        assert f'hash: {write_hash}' in info

    async def test_crlf_write_expected_hash_handshake(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """`write_file` accepts the hash `read_file` reports for a CRLF file."""
        await toolset.write_file('crlf-cc.txt', 'alpha\r\nbeta\r\n', workspace=ws)
        read_hash = _reported_hash(await toolset.read_file('crlf-cc.txt', workspace=ws))

        result = await toolset.write_file('crlf-cc.txt', 'gamma\r\ndelta\r\n', expected_hash=read_hash, workspace=ws)
        assert _reported_hash(result) == _hash('gamma\r\ndelta\r\n')
        assert (fs_root / 'crlf-cc.txt').read_bytes() == b'gamma\r\ndelta\r\n'

    async def test_invalid_utf8_read_edit_round_trip_hashes_agree(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """`edit_file` accepts the hash `read_file` reports for a file that is not valid UTF-8.

        The edit touches valid text only, so the undecodable byte is written back as it was.
        """
        raw = 'café\nline two\n'.encode('cp1252')
        (fs_root / 'legacy.txt').write_bytes(raw)
        read_hash = _reported_hash(await toolset.read_file('legacy.txt', workspace=ws))
        assert read_hash == hashlib.sha256(raw).hexdigest()[:12]

        edit_result = await toolset.edit_file(
            'legacy.txt', 'line two', 'line TWO', expected_hash=read_hash, workspace=ws
        )

        assert (fs_root / 'legacy.txt').read_bytes() == b'caf\xe9\nline TWO\n'
        assert _reported_hash(edit_result) == _reported_hash(await toolset.read_file('legacy.txt', workspace=ws))

    async def test_invalid_utf8_edit_checks_the_hash(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'legacy.txt').write_bytes(b'caf\xe9\n')
        with pytest.raises(ModelRetry, match='Conflict'):
            await toolset.edit_file('legacy.txt', 'caf', 'tea', expected_hash='stale_hash_', workspace=ws)
        assert (fs_root / 'legacy.txt').read_bytes() == b'caf\xe9\n'

    async def test_invalid_utf8_edit_of_a_replacement_character_is_refused(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """`read_file` shows an undecodable byte as U+FFFD, which does not match the byte itself."""
        (fs_root / 'legacy.txt').write_bytes(b'caf\xe9\n')
        with pytest.raises(ModelRetry, match='not valid UTF-8'):
            await toolset.edit_file('legacy.txt', 'caf\ufffd', 'coffee', workspace=ws)
        assert (fs_root / 'legacy.txt').read_bytes() == b'caf\xe9\n'

    async def test_edit_does_not_write_a_lone_surrogate_as_a_byte(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """Only the file's own undecodable bytes are carried through, never text the model passed."""
        (fs_root / 'legacy.txt').write_bytes(b'caf\xe9\n')
        with pytest.raises(ModelRetry, match="can't encode"):
            await toolset.edit_file('legacy.txt', 'caf', '\udce9', workspace=ws)
        assert (fs_root / 'legacy.txt').read_bytes() == b'caf\xe9\n'

    async def test_lf_write_still_writes_plain_newlines(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """LF content is untouched by the no-translation write path."""
        content = 'alpha\nbeta\n'
        write_hash = _reported_hash(await toolset.write_file('lf-new.txt', content, workspace=ws))
        assert write_hash == _hash(content)
        assert (fs_root / 'lf-new.txt').read_bytes() == b'alpha\nbeta\n'
        assert _reported_hash(await toolset.read_file('lf-new.txt', workspace=ws)) == write_hash


class TestListDirectory:
    async def test_list_root(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.list_directory('.', workspace=ws)
        assert 'hello.txt' in result
        assert 'subdir/' in result

    async def test_list_subdir(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.list_directory('subdir', workspace=ws)
        assert 'nested.py' in result

    async def test_listed_links_leading_outside_the_root_cannot_be_opened(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend, outside: Path
    ) -> None:
        """Listings name entries without resolving them; every read or write re-checks the real path."""
        (fs_root / 'escape_link.txt').symlink_to(outside / 'secret.txt')
        (fs_root / 'escape_dir').symlink_to(outside)
        (fs_root / 'inner_link.txt').symlink_to(fs_root / 'hello.txt')
        result = await toolset.list_directory('.', workspace=ws)
        assert 'inner_link.txt  (' in result
        assert 'escape_link.txt' in result
        refusal = r'leads outside root_dir .* through a symlink'
        with pytest.raises(ModelRetry, match=refusal):
            await toolset.read_file('escape_link.txt', workspace=ws)
        with pytest.raises(ModelRetry, match=refusal):
            await toolset.write_file('escape_link.txt', 'x', workspace=ws)
        with pytest.raises(ModelRetry, match=refusal):
            await toolset.list_directory('escape_dir', workspace=ws)
        assert (outside / 'secret.txt').read_text() == 'escaped!\n'

    async def test_list_skips_dangling_symlink(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """A link to a missing in-root target has no size to report, so it isn't listed."""
        (fs_root / 'dangling.txt').symlink_to(fs_root / 'gone.txt')
        result = await toolset.list_directory('.', workspace=ws)
        assert 'dangling.txt' not in result
        assert 'hello.txt' in result

    async def test_list_not_a_dir(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry):
            await toolset.list_directory('hello.txt', workspace=ws)

    async def test_list_skips_hidden(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        # Dotfiles/dot-directories are hidden, matching find_files/search_files.
        result = await toolset.list_directory('.', workspace=ws)
        assert 'hello.txt' in result
        assert '.hidden' not in result
        assert '.git' not in result

    async def test_list_shows_sizes(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.list_directory('.', workspace=ws)
        assert 'bytes' in result

    async def test_list_shows_dir_indicator(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.list_directory('.', workspace=ws)
        assert 'subdir/' in result

    async def test_list_empty_directory(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'empty').mkdir()
        result = await toolset.list_directory('empty', workspace=ws)
        assert result == '(empty directory)'

    async def test_list_shows_protected_entries(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'protected.txt').write_text('protected marker\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=['*'],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )

        assert 'protected.txt' in await ts.list_directory('.', workspace=ws)

    async def test_list_root_allowed_patterns_filters_entries(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # A file-shaped allowed pattern must not make the root unlistable: '.'
        # is always listed, and entries are filtered against the pattern.
        (fs_root / 'keep.py').write_text('ok\n')
        (fs_root / 'skip.md').write_text('ok\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=['*.py'],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.list_directory('.', workspace=ws)
        assert 'keep.py' in result
        assert 'skip.md' not in result

    async def test_list_hides_denied_entries(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'visible.txt').write_text('ok\n')
        (fs_root / 'creds.secret').write_text('hunter2\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.list_directory('.', workspace=ws)
        assert 'visible.txt' in result
        assert 'creds.secret' not in result

    async def test_list_truncation(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        for i in range(20):
            (fs_root / f'file{i}.dat').write_text(f'{i}\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=5,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.list_directory('.', workspace=ws)
        lines = result.splitlines()
        assert len(lines) == 7
        assert lines[-2] == '[... truncated at 5 entries]'
        assert lines[-1].startswith('[3 hidden entries omitted')

    async def test_list_at_cap_is_not_marked_truncated(self, tmp_path: Path, ws: LocalWorkspaceBackend) -> None:
        for i in range(3):
            (tmp_path / f'cap{i}.dat').write_text('x\n')
        ts = FileSystemToolset(
            root_dir=tmp_path,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=3,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.list_directory('.', workspace=ws)
        assert [line.split(' ')[0] for line in result.splitlines()] == ['cap0.dat', 'cap1.dat', 'cap2.dat']


class TestSearchFiles:
    async def test_denied_directory_protects_descendants(self, fs_root: Path) -> None:
        (fs_root / 'private').mkdir()
        (fs_root / 'private' / 'secret.txt').write_text('needle\n')
        toolset = FileSystem[None](root_dir=fs_root, denied_patterns=['private']).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = LocalWorkspaceBackend(fs_root)
        with pytest.raises(ModelRetry, match='denied'):
            await toolset.read_file('private/secret.txt', workspace=workspace)
        assert 'private' not in await toolset.find_files('**/*.txt', workspace=workspace)
        assert 'private' not in await toolset.search_files('needle', workspace=workspace)

    async def test_explicit_hidden_directory_can_be_searched(self, fs_root: Path) -> None:
        (fs_root / '.github' / 'workflows').mkdir(parents=True)
        (fs_root / '.github' / 'workflows' / 'ci.txt').write_text('needle\n')
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = LocalWorkspaceBackend(fs_root)
        assert await toolset.find_files('**/*.txt', path='.github', workspace=workspace) == '.github/workflows/ci.txt'
        assert await toolset.search_files('needle', path='.github', workspace=workspace) == (
            '[1 matching line in 1 file]\n.github/workflows/ci.txt:1:needle'
        )
        assert await toolset.list_directory('.github', workspace=workspace) == '.github/workflows/'

    async def test_explicit_hidden_directory_in_pattern_is_walked(self, fs_root: Path) -> None:
        (fs_root / '.github' / 'workflows').mkdir(parents=True)
        (fs_root / '.github' / 'workflows' / 'ci.yml').write_text('needle\n')
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = FilesystemOnlyWorkspace(fs_root)
        assert await toolset.find_files('.github/**/*.yml', workspace=workspace) == '.github/workflows/ci.yml'
        assert await toolset.search_files('needle', include_glob='.github/**/*.yml', workspace=workspace) == (
            '[1 matching line in 1 file]\n.github/workflows/ci.yml:1:needle'
        )

    async def test_many_globstars_match_without_blowup(self, tmp_path: Path) -> None:
        # Each `**` tries every split of the remaining path; unmemoized, this is C(40, 20) splits per entry.
        deep = tmp_path.joinpath(*['d'] * 20)
        deep.mkdir(parents=True)
        (deep / 'file.txt').write_text('x')
        toolset = FileSystem[None](root_dir=tmp_path).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = LocalWorkspaceBackend(tmp_path)
        globstars = '/'.join(['**'] * 20)
        assert await toolset.find_files(f'{globstars}/*.md', workspace=workspace) == 'No matches found.'
        assert await toolset.find_files(f'{globstars}/*.txt', workspace=workspace) == '/'.join(
            ['d'] * 20 + ['file.txt']
        )

    async def test_symlinked_directory_loop_does_not_duplicate_matches(self, fs_root: Path) -> None:
        (fs_root / 'loop').symlink_to('.', target_is_directory=True)
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        found = await toolset.find_files('**/*.txt', workspace=LocalWorkspaceBackend(fs_root))
        assert found.splitlines().count('hello.txt') == 1
        assert not any('loop/' in line for line in found.splitlines())

    async def test_skips_large_and_unreadable_files(self, fs_root: Path) -> None:
        (fs_root / 'large.txt').write_text('needle' * 2_000_000)
        (fs_root / 'unreadable.txt').write_text('needle')
        (fs_root / 'good.txt').write_text('needle')
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        backend = FailingWorkspace(fs_root, {'read_bytes': WorkspaceError('unreadable')}, where='unreadable.txt')
        # A read-only workspace runs no commands, so the search walks, with the file sizes its listings report.
        workspace = ReadOnlyWorkspace(Workspace(backend))
        assert (await toolset.search_files('needle', workspace=workspace)).splitlines() == [
            '[1 matching line in 1 file]',
            'good.txt:1:needle',
            '[2 files skipped (too large or unreadable): large.txt, unreadable.txt]',
            '[3 hidden entries omitted; name a hidden path explicitly to include it]',
        ]
        assert await toolset.search_files('needle', path='large.txt', workspace=workspace) == (
            '[1 files skipped (too large or unreadable): large.txt]'
        )

    @pytest.mark.parametrize(
        ('pattern', 'line'),
        [
            pytest.param('(a+)+$', 'a' * 5000 + '!', id='nested-repetition'),
            pytest.param('a*a*a*a*b', 'a' * 5000, id='adjacent-quantifiers'),
            pytest.param('(a|a)*b', 'a' * 5000, id='overlapping-alternatives'),
            pytest.param('.*.*.*.*x', 'a' * 5000, id='polynomial'),
        ],
    )
    async def test_backtracking_patterns_search_in_linear_time_in_python(
        self, fs_root: Path, ws: LocalWorkspaceBackend, monkeypatch: pytest.MonkeyPatch, pattern: str, line: str
    ) -> None:
        # The search runs on the event loop, so it must not use Python's backtracking `re`, which can take
        # exponential or high polynomial time on these patterns and has no timeout. Patterns `re` compiles
        # here fail the test if they're used to search.
        class UnsearchablePattern:
            def search(self, *args: object) -> None:  # pragma: no cover
                raise AssertionError('searched with Python `re`')

        def compile_without_search(pattern: str, flags: int = 0) -> UnsearchablePattern:
            re.compile(pattern, flags)  # keep the invalid-pattern check
            return UnsearchablePattern()

        guarded_re = SimpleNamespace(
            **{name: getattr(re, name) for name in dir(re) if not name.startswith('__')},
        )
        guarded_re.compile = compile_without_search
        monkeypatch.setattr('pydantic_ai_harness.file_system._toolset.re', guarded_re)

        (fs_root / 'long.txt').write_text(line + '\n')
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        result = await toolset.search_files(pattern, path='long.txt', workspace=ReadOnlyWorkspace(Workspace(ws)))
        assert result == 'No matches found.'

    @pytest.mark.parametrize('pattern', ['foo(?=bar)', 'foo(?!bar)', '(?<=x)foo', r'(foo)\1'])
    async def test_patterns_the_linear_engine_cannot_compile_are_refused_in_python(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend, pattern: str
    ) -> None:
        with pytest.raises(
            ModelRetry, match="syntax the linear-time engine this workspace searches with doesn't support"
        ):
            await toolset.search_files(pattern, workspace=ReadOnlyWorkspace(Workspace(ws)))

    async def test_previously_refused_nested_groups_search_in_python(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        # The old heuristic refused harmless patterns like this one; the linear-time engine searches them.
        result = await toolset.search_files('(li(ne)+)+[0-9]', workspace=ReadOnlyWorkspace(Workspace(ws)))
        assert 'multi.txt' in result

    async def test_search_basic(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('Hello', workspace=ws)
        assert 'hello.txt:1:Hello, world!' in result

    async def test_search_regex(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files(r'line\d', workspace=ws)
        assert 'multi.txt' in result

    async def test_search_no_matches(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('ZZZZNOTHERE', workspace=ws)
        assert result == 'No matches found.'

    async def test_search_skips_hidden(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('secret', workspace=ws)
        assert '.hidden' not in result

    async def test_search_skips_binary(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('.', workspace=ws)
        assert 'binary.bin' not in result

    async def test_search_invalid_regex(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='Invalid regex'):
            await toolset.search_files('[invalid', workspace=ws)

    async def test_search_regex_repetition_overflow(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='Invalid regex pattern: the repetition number is too large'):
            await toolset.search_files('a{99999999999}', workspace=ws)

    async def test_search_include_glob(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('print', include_glob='*.py', workspace=ws)
        assert 'nested.py' in result

    async def test_search_include_glob_excludes(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.search_files('Hello', include_glob='*.py', workspace=ws)
        assert result == 'No matches found.'

    async def test_search_in_specific_file(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.search_files('line', path='multi.txt', workspace=ws)
        assert 'multi.txt' in result

    async def test_search_truncation(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # Create many matching files
        for i in range(20):
            (fs_root / f'match{i}.txt').write_text('findme\n' * 100)
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=50,
            max_find_results=1000,
        )
        result = await ts.search_files('findme', workspace=FilesystemOnlyWorkspace(fs_root))
        assert 'truncated at 50 matches' in result

    async def test_search_includes_protected_files(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'protected.txt').write_text('protected marker\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=['*'],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )

        assert 'protected.txt:1:protected marker' in await ts.search_files('protected marker', workspace=ws)

    async def test_search_skips_denied_files(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'visible.txt').write_text('lookhere\n')
        (fs_root / 'creds.secret').write_text('lookhere\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.search_files('lookhere', workspace=ws)
        assert 'visible.txt' in result
        assert 'creds.secret' not in result

    async def test_search_only_matches_allowed_files(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # The search root ('.') isn't required to match allowed_patterns; only
        # the matched files are filtered against it per-entry.
        (fs_root / 'keep.py').write_text('findme\n')
        (fs_root / 'skip.md').write_text('findme\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=['*.py'],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.search_files('findme', workspace=ws)
        assert 'keep.py' in result
        assert 'skip.md' not in result

    async def test_search_truncates_within_a_single_file(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'many.txt').write_text('findme\n' * 100)
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=5,
            max_find_results=1000,
        )
        result = await ts.search_files('findme', workspace=FilesystemOnlyWorkspace(fs_root))
        lines = result.splitlines()
        assert lines[0] == '[at least 5 matching lines in at least 1 file, showing the first 5 lines]'
        assert lines[6] == '[... truncated at 5 matches]'

    async def test_search_at_cap_is_not_marked_truncated(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'exact.txt').write_text('capmarker\ncapmarker\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=2,
            max_find_results=1000,
        )
        result = await ts.search_files('capmarker', workspace=ws)
        assert result.splitlines() == ['[2 matching lines in 1 file]', 'exact.txt:1:capmarker', 'exact.txt:2:capmarker']

    async def test_search_at_cap_across_files_is_not_marked_truncated(
        self, fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'one.txt').write_text('capmarker\n')
        (fs_root / 'two.txt').write_text('capmarker\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=2,
            max_find_results=1000,
        )
        result = await ts.search_files('capmarker', workspace=ws)
        assert result.splitlines() == ['[2 matching lines in 2 files]', 'one.txt:1:capmarker', 'two.txt:1:capmarker']

    async def test_search_with_zero_cap_returns_no_matches(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # FileSystemToolset is public, so it can be built without the capability's
        # positive-integer validation.
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=0,
            max_find_results=1000,
        )
        result = await ts.search_files('Hello', workspace=FilesystemOnlyWorkspace(fs_root))
        assert result.splitlines()[0] == '[... truncated at 0 matches]'

    async def test_search_skips_links_leading_outside_the_root(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend, outside: Path
    ) -> None:
        (fs_root / 'escape_link.txt').symlink_to(outside / 'secret.txt')
        (fs_root / 'escape_dir').symlink_to(outside)
        assert await toolset.search_files('escaped', workspace=ws) == 'No matches found.'
        # A read-only workspace runs no commands, so the search walks the files itself.
        assert 'escape' not in await toolset.search_files('escaped', workspace=ReadOnlyWorkspace(Workspace(ws)))


class TestFindFiles:
    async def test_find_glob(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('*.txt', workspace=ws)
        assert 'hello.txt' in result
        assert 'multi.txt' in result

    async def test_find_recursive(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('**/*.py', workspace=ws)
        assert 'nested.py' in result

    async def test_find_no_matches(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('*.xyz', workspace=ws)
        assert result == 'No matches found.'

    async def test_find_skips_hidden(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('*', workspace=ws)
        assert '.hidden' not in result
        assert '.git' not in result

    async def test_find_does_not_descend_a_directory_leading_outside_the_root(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend, outside: Path
    ) -> None:
        (fs_root / 'escape_dir').symlink_to(outside)
        (fs_root / 'inner_dir').symlink_to(fs_root / 'subdir')
        result = await toolset.find_files('**', workspace=ws)
        assert 'secret.txt' not in result
        assert 'subdir/nested.py' in result
        assert 'inner_dir/nested.py' not in result

    async def test_find_skips_dangling_symlink(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'dangling.txt').symlink_to(fs_root / 'gone.txt')
        result = await toolset.find_files('*.txt', workspace=ws)
        assert 'dangling.txt' not in result
        assert 'hello.txt' in result

    async def test_find_absolute_pattern_rejected(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='must be relative to the search path'):
            await toolset.find_files('/etc/*', workspace=ws)

    async def test_find_at_cap_is_not_marked_truncated(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        for i in range(3):
            (fs_root / f'cap{i}.dat').write_text('x\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=3,
        )
        result = await ts.find_files('*.dat', workspace=ws)
        assert result.splitlines() == ['cap0.dat', 'cap1.dat', 'cap2.dat']

    async def test_find_not_a_dir(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry):
            await toolset.find_files('*.txt', path='hello.txt', workspace=ws)

    async def test_find_in_subdir(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('*.py', path='subdir', workspace=ws)
        assert 'nested.py' in result

    async def test_find_directories(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.find_files('sub*', workspace=ws)
        assert 'subdir/' in result

    async def test_find_truncation(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        for i in range(20):
            (fs_root / f'file{i}.dat').write_text(f'{i}\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=5,
        )
        result = await ts.find_files('*.dat', workspace=ws)
        assert 'truncated at 5 matches' in result

    async def test_find_includes_protected_files(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'protected.txt').write_text('protected marker\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=['*'],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )

        assert 'protected.txt' in await ts.find_files('*.txt', workspace=ws)

    async def test_find_hides_denied_entries(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'visible.txt').write_text('ok\n')
        (fs_root / 'creds.secret').write_text('hunter2\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.find_files('*', workspace=ws)
        assert 'visible.txt' in result
        assert 'creds.secret' not in result

    async def test_find_only_shows_allowed_entries(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # The find root ('.') isn't required to match allowed_patterns; only
        # the matched entries are filtered against it per-entry.
        (fs_root / 'keep.py').write_text('ok\n')
        (fs_root / 'skip.md').write_text('ok\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=['*.py'],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        result = await ts.find_files('*', workspace=ws)
        assert 'keep.py' in result
        assert 'skip.md' not in result


class TestResolveSymlinkLoop:
    @pytest.mark.parametrize('op', ['read_file', 'list_directory', 'search_files', 'find_files', 'file_info'])
    async def test_real_symlink_loop_is_reported(
        self, toolset: FileSystemToolset[None], fs_root: Path, op: str, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'loop').symlink_to(fs_root / 'loop')
        calls = {
            'read_file': lambda: toolset.read_file('loop', workspace=ws),
            'list_directory': lambda: toolset.list_directory('loop', workspace=ws),
            'search_files': lambda: toolset.search_files('text', path='loop', workspace=ws),
            'find_files': lambda: toolset.find_files('*', path='loop', workspace=ws),
            'file_info': lambda: toolset.file_info('loop', workspace=ws),
        }

        with pytest.raises(ModelRetry, match='resolves through a symlink loop'):
            await calls[op]()


class TestReadSideOSErrors:
    # The workspace reports an over-long name from whichever call reaches it
    # first, so the message differs by operation. What must hold
    # everywhere is that the run survives.
    @pytest.mark.parametrize('op', ['read_file', 'edit_file', 'list_directory', 'file_info'])
    async def test_long_name_is_recoverable(
        self, toolset: FileSystemToolset[None], op: str, ws: LocalWorkspaceBackend
    ) -> None:
        long = 'x' * 300
        calls = {
            'read_file': lambda: toolset.read_file(long, workspace=ws),
            'edit_file': lambda: toolset.edit_file(long, 'a', 'b', workspace=ws),
            'list_directory': lambda: toolset.list_directory(long, workspace=ws),
            'file_info': lambda: toolset.file_info(long, workspace=ws),
        }
        with pytest.raises(ModelRetry):
            await calls[op]()

    async def test_walker_long_path_is_recoverable(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='name is too long'):
            await toolset.search_files('hello', path='x' * 300, workspace=ws)


class TestWriteFileOSErrors:
    async def test_write_name_too_long(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='name is too long'):
            await toolset.write_file('x' * 300, 'content', workspace=ws)

    async def test_write_through_symlink_loop(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'loop').symlink_to(fs_root / 'loop')
        # The workspace's `stat` reports ELOOP, which the errno table names.
        with pytest.raises(ModelRetry, match='symlink loop'):
            await toolset.write_file('loop', 'content', workspace=ws)

    async def test_write_non_recoverable_errno_propagates(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'write_bytes': OSError(errno.ENOSPC, 'No space left on device')})
        with pytest.raises(OSError, match='No space left on device'):
            await toolset.write_file('new.txt', 'content', workspace=workspace)

    async def test_write_windows_invalid_name_is_recoverable(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        class WindowsInvalidNameError(OSError):
            winerror = 123

        error = WindowsInvalidNameError(errno.EINVAL, 'The filename, directory name, or volume label is incorrect')
        with pytest.raises(ModelRetry, match='path name is invalid'):
            await toolset.write_file('bad<name', 'content', workspace=FailingWorkspace(fs_root, {'write_bytes': error}))

    async def test_write_einval_without_windows_invalid_name_propagates(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'write_bytes': OSError(errno.EINVAL, 'Invalid argument')})
        with pytest.raises(OSError, match='Invalid argument'):
            await toolset.write_file('new.txt', 'content', workspace=workspace)

    async def test_write_illegal_byte_sequence_is_recoverable(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'write_bytes': OSError(errno.EILSEQ, 'Illegal byte sequence')})
        with pytest.raises(ModelRetry, match='filesystem cannot represent'):
            await toolset.write_file('bad-name', 'content', workspace=workspace)


class TestWalkerEntryResolution:
    """Walkers authorize entries by their root-relative spelling, matching `read_file`."""

    async def test_patterns_apply_to_the_link_and_its_target(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        """A link to a denied file is denied for every tool that reads it; a listing still names it."""
        (fs_root / 'creds.secret').write_text('hunter2\n')
        (fs_root / 'alias.txt').symlink_to(fs_root / 'creds.secret')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        with pytest.raises(ModelRetry, match='denied by pattern'):
            await ts.read_file('creds.secret', workspace=ws)
        with pytest.raises(ModelRetry, match='denied by pattern'):
            await ts.read_file('alias.txt', workspace=ws)
        listing = await ts.list_directory('.', workspace=ws)
        assert 'alias.txt' in listing and 'creds.secret' not in listing
        assert await ts.search_files('hunter2', workspace=ws) == 'No matches found.'

    async def test_in_root_alias_to_allowed_target_stays_visible(
        self, fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'alias.txt').symlink_to(fs_root / 'hello.txt')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['*.secret'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'alias.txt' in await ts.list_directory('.', workspace=ws)
        assert 'alias.txt' in await ts.find_files('*.txt', workspace=ws)
        assert 'alias.txt:1:Hello, world!' in await ts.search_files('Hello', workspace=FilesystemOnlyWorkspace(ws))

    @pytest.mark.parametrize('backend', ['walk', 'ripgrep', 'posix'])
    async def test_search_applies_allowed_patterns_to_the_real_path(
        self, tmp_path: Path, no_rg_path: str, backend: str
    ) -> None:
        """A link the allowed patterns cover, to a file they don't, is not searched, as a target or under one."""
        (tmp_path / 'src').mkdir()
        (tmp_path / 'secrets').mkdir()
        (tmp_path / 'src' / 'ok.txt').write_text('needle\n')
        (tmp_path / 'secrets' / 'key.txt').write_text('needle\n')
        (tmp_path / 'src' / 'link').symlink_to(tmp_path / 'secrets' / 'key.txt')
        (tmp_path / 'src' / 'alias').symlink_to(tmp_path / 'src' / 'ok.txt')
        ts = FileSystemToolset(
            root_dir=tmp_path,
            allowed_patterns=['src/**'],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        workspace = {
            # A read-only workspace runs no commands, so the search walks the files itself.
            'walk': ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))),
            'ripgrep': LocalWorkspaceBackend(tmp_path),
            'posix': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}),
        }[backend]
        with pytest.raises(ModelRetry, match='does not match any allowed pattern'):
            await ts.read_file('src/link', workspace=workspace)
        assert await ts.search_files('needle', path='src/link', workspace=workspace) == 'No matches found.'
        assert await ts.search_files('needle', path='src/alias', workspace=workspace) == (
            '[1 matching line in 1 file]\nsrc/alias:1:needle'
        )
        in_directory = await ts.search_files('needle', path='src', workspace=workspace)
        assert 'src/ok.txt:1:needle' in in_directory
        assert 'src/link' not in in_directory


class TestCreateDirectory:
    async def test_create_basic(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.create_directory('newdir', workspace=ws)
        assert 'Created directory' in result
        assert (fs_root / 'newdir').is_dir()

    async def test_create_nested(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        await toolset.create_directory('a/b/c', workspace=ws)
        assert (fs_root / 'a' / 'b' / 'c').is_dir()

    async def test_create_existing_ok(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.create_directory('subdir', workspace=ws)
        assert 'Created directory' in result

    async def test_create_protected_blocked(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='protected'):
            await toolset.create_directory('.git/hooks', workspace=ws)

    async def test_create_name_too_long(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='name is too long'):
            await toolset.create_directory('x' * 300, workspace=ws)

    async def test_create_illegal_byte_sequence_is_recoverable(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'make_dir': OSError(errno.EILSEQ, 'Illegal byte sequence')})
        with pytest.raises(ModelRetry, match='filesystem cannot represent'):
            await toolset.create_directory('bad-name', workspace=workspace)

    async def test_create_non_recoverable_errno_propagates(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'make_dir': OSError(errno.EROFS, 'Read-only file system')})
        with pytest.raises(OSError, match='Read-only file system'):
            await toolset.create_directory('newdir', workspace=workspace)

    async def test_create_over_existing_file(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match=r"'hello.txt' exists and is not a directory"):
            await toolset.create_directory('hello.txt', workspace=ws)

    async def test_create_under_existing_file(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match=r"'hello.txt/nested' has a parent that is not a directory"):
            await toolset.create_directory('hello.txt/nested', workspace=ws)


class TestFileInfo:
    async def test_info_file(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.file_info('hello.txt', workspace=ws)
        assert 'type: file' in result
        assert 'size:' in result
        assert 'lines:' in result
        assert 'hash:' in result
        assert 'binary: False' in result

    async def test_info_directory(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.file_info('subdir', workspace=ws)
        assert 'type: directory' in result

    async def test_info_binary(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.file_info('binary.bin', workspace=ws)
        assert 'binary: True' in result
        assert 'lines:' not in result

    async def test_info_not_found(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        assert await toolset.file_info('nonexistent', workspace=ws) == 'Path not found: nonexistent'

    async def test_info_symlink(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # The link target is stored as an absolute path; the tool must report
        # it relative to the root, never as the absolute host path.
        link = fs_root / 'link.txt'
        link.symlink_to(fs_root / 'hello.txt')
        result = await toolset.file_info('link.txt', workspace=ws)
        assert 'type: file' in result
        assert 'symlink_target: hello.txt' in result
        _assert_no_host_root(result, fs_root)

    async def test_info_symlink_through_a_wrapped_workspace(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # A facade over a facade still reaches the command-capable backend underneath.
        (fs_root / 'link.txt').symlink_to(fs_root / 'hello.txt')
        result = await toolset.file_info('link.txt', workspace=Workspace(Workspace(ws)))
        assert 'symlink_target: hello.txt' in result

    async def test_info_symlink_unreported_on_a_read_only_workspace(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # A read-only workspace refuses `run`, so there is no `readlink` to ask; the rest is reported.
        (fs_root / 'link.txt').symlink_to(fs_root / 'hello.txt')
        result = await toolset.file_info('link.txt', workspace=ReadOnlyWorkspace(Workspace(ws)))
        assert 'type: file' in result
        assert 'symlink_target' not in result


class TestMutationKillers:
    async def test_write_file_with_hash_on_new_file(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """When a file doesn't exist, expected_hash should be ignored and the write should succeed."""
        result = await toolset.write_file('brand_new.txt', 'new content\n', expected_hash='any_hash_val', workspace=ws)
        assert 'Wrote' in result
        assert (fs_root / 'brand_new.txt').read_text() == 'new content\n'

    async def test_edit_file_single_match_succeeds(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'unique.txt').write_text('unique text here\n')
        result = await toolset.edit_file('unique.txt', 'unique text', 'replaced text', workspace=ws)
        assert 'Edited' in result
        assert (fs_root / 'unique.txt').read_text() == 'replaced text here\n'

    async def test_edit_file_zero_matches_raises(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='old_text not found'):
            await toolset.edit_file('hello.txt', 'DEFINITELY NOT IN FILE', 'x', workspace=ws)

    async def test_search_truncation_stops_after_limit(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        # Create many files with 1 match each so truncation is per-file
        for i in range(10):
            (fs_root / f'searchable{i}.txt').write_text(f'match_this_{i}\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=5,
            max_find_results=1000,
        )
        result = await ts.search_files('match_this', workspace=FilesystemOnlyWorkspace(fs_root))
        lines = result.strip().split('\n')
        # Truncation check is after each file, so 5 matches + truncation msg
        # Ensure we don't get all 10 matches
        match_lines = [ln for ln in lines if ln.startswith('searchable')]
        assert len(match_lines) <= 5
        assert any('truncated at 5 matches' in line for line in lines)

    async def test_find_truncation_stops_after_limit(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        for i in range(10):
            (fs_root / f'findme{i:02d}.dat').write_text(f'{i}\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=3,
        )
        result = await ts.find_files('*.dat', workspace=ws)
        lines = result.strip().split('\n')
        # Should have exactly 4 lines: 3 matches + 1 truncation message
        assert len(lines) == 4
        assert 'truncated at 3 matches' in lines[-1]

    async def test_read_file_default_limit_used(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # Create file with more lines than we'd see with limit=0
        (fs_root / 'big.txt').write_text('\n'.join(f'line{i}' for i in range(100)) + '\n')
        result = await toolset.read_file('big.txt', workspace=ws)
        # All 100 lines should be present since max_read_lines is 2000
        assert 'line99' in result

    async def test_list_directory_with_files_not_empty(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.list_directory('subdir', workspace=ws)
        assert result != '(empty directory)'
        assert 'nested.py' in result

    async def test_search_in_file_returns_only_that_file(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # Both files contain 'Hello' / 'hello' but searching a specific file should only return from that file
        (fs_root / 'other.txt').write_text('Hello from other\n')
        result = await toolset.search_files('Hello', path='hello.txt', workspace=ws)
        assert 'hello.txt' in result
        assert 'other.txt' not in result

    async def test_file_info_non_binary_shows_lines_and_hash(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.file_info('hello.txt', workspace=ws)
        assert 'lines: 1' in result
        assert 'hash:' in result
        assert 'binary: False' in result

    async def test_file_info_binary_no_lines_no_hash(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.file_info('binary.bin', workspace=ws)
        assert 'binary: True' in result
        assert 'lines:' not in result
        assert 'hash:' not in result

    async def test_safe_resolve_passes_write_flag(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # Protected patterns block writes but allow reads
        (fs_root / '.env.local').write_text('SECRET=x\n')
        # Read should work (write=False internally)
        result = await toolset.read_file('.env.local', workspace=ws)
        assert 'SECRET=x' in result
        # Write should be blocked (write=True internally)
        with pytest.raises(ModelRetry, match='protected'):
            await toolset.write_file('.env.local', 'HACKED\n', workspace=ws)

    async def test_read_file_hash_is_real_hash(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.read_file('hello.txt', workspace=ws)
        # The actual hash should be a hex string, not 'None'
        assert 'hash:None' not in result
        # Verify the hash matches what we'd compute
        expected_hash = _hash('Hello, world!\n')
        assert f'hash:{expected_hash}' in result

    async def test_read_file_non_ascii_content(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """With invalid UTF-8 bytes, the tool should not crash -- it should use replacement chars."""
        # Write raw bytes that are invalid UTF-8
        (fs_root / 'broken_utf8.txt').write_bytes(b'hello \xff\xfe world\n')
        result = await toolset.read_file('broken_utf8.txt', workspace=ws)
        # Should not crash, content should contain replacement characters
        assert 'hello' in result
        assert 'world' in result

    async def test_read_file_default_offset_starts_at_first_line(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        """The first line must be included when no offset is specified."""
        result = await toolset.read_file('multi.txt', workspace=ws)
        assert '     1\tline1' in result

    async def test_toolset_tool_names(self, toolset: FileSystemToolset[None]) -> None:
        """Verify tools are registered with correct names."""
        tool_names = set(toolset.tools.keys())
        assert 'read_file' in tool_names
        assert 'write_file' in tool_names
        assert 'edit_file' in tool_names
        assert 'list_directory' in tool_names
        assert 'search_files' in tool_names
        assert 'find_files' in tool_names
        assert 'create_directory' in tool_names
        assert 'file_info' in tool_names

    async def test_write_file_output_format(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.write_file('fmt.txt', 'ab\ncd\n', workspace=ws)
        # Verify specific format: chars, lines, path, hash
        assert 'Wrote 6 chars (2 lines) to fmt.txt.' in result
        assert 'hash:' in result
        # Verify hash is a real hex hash not None
        assert 'hash:None' not in result

    async def test_write_file_counts_a_final_line_without_a_line_feed(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        assert 'Wrote 3 chars (2 lines) to f.txt.' in await toolset.write_file('f.txt', 'a\nb', workspace=ws)

    async def test_edit_file_output_format(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        result = await toolset.edit_file('hello.txt', 'Hello, world!', 'Hi', workspace=ws)
        assert result.startswith('Edited hello.txt.')
        assert 'hash:' in result
        assert 'hash:None' not in result

    async def test_list_directory_exact_size(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.list_directory('.', workspace=ws)
        # hello.txt has 'Hello, world!\n' = 14 bytes
        assert '14 bytes' in result

    async def test_list_directory_error_message(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match='Not a directory'):
            await toolset.list_directory('hello.txt', workspace=ws)

    async def test_find_files_error_message(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='Not a directory'):
            await toolset.find_files('*.txt', path='hello.txt', workspace=ws)

    @pytest.mark.parametrize('pattern', ['.', '..', 'a/../b', '', '/'])
    async def test_find_files_invalid_pattern(
        self, toolset: FileSystemToolset[None], pattern: str, ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match=r'not a valid glob pattern|must be relative'):
            await toolset.find_files(pattern, workspace=ws)

    async def test_file_info_exact_size(self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend) -> None:
        result = await toolset.file_info('hello.txt', workspace=ws)
        assert '14 bytes' in result

    async def test_search_with_invalid_utf8_file(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        """A file with invalid UTF-8 (but no null bytes = not binary) should be searchable."""
        # Write a file with invalid UTF-8 but no null bytes (not detected as binary)
        (fs_root / 'bad_encoding.txt').write_bytes(b'marker_text \xff\xfe end\n')
        result = await toolset.search_files('marker_text', workspace=ws)
        # Should find the file even with broken encoding
        assert 'bad_encoding.txt' in result

    async def test_search_binary_skip_does_not_stop_iteration(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        """A binary file must be skipped, but subsequent text files must still be searched."""
        # binary.bin exists in the fixture and comes before 'hello.txt' alphabetically
        result = await toolset.search_files('Hello', workspace=ws)
        # hello.txt must still be found (binary.bin didn't break the loop)
        assert 'hello.txt' in result

    async def test_find_hidden_skip_does_not_stop_iteration(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        """Hidden files must be skipped, but subsequent visible files must still appear."""
        # .hidden comes before hello.txt alphabetically -- skipping must not break the loop
        result = await toolset.find_files('*', workspace=ws)
        assert 'hello.txt' in result
        assert 'multi.txt' in result


class TestFileSystemCapability:
    def test_default_construction(self) -> None:
        fs = FileSystem()
        assert fs.root_dir is None
        assert fs.max_read_lines == 2000

    def test_custom_construction(self, tmp_path: Path) -> None:
        fs = FileSystem(
            root_dir=tmp_path,
            allowed_patterns=['*.py'],
            denied_patterns=['test_*'],
            max_read_lines=500,
        )
        assert fs.max_read_lines == 500

    def test_get_toolset_returns_toolset(self, tmp_path: Path) -> None:
        fs = FileSystem(root_dir=tmp_path)
        toolset = fs.get_toolset()
        assert isinstance(toolset, FileSystemToolset)

    async def test_read_only_exposes_exactly_read_only_tools(self, tmp_path: Path) -> None:
        filesystem = FileSystem[None](root_dir=tmp_path, read_only=True)
        context = RunContext(
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            run_id='test',
            workspace=Workspace(LocalWorkspaceBackend(tmp_path)),
        )

        tools = await filesystem.get_toolset().get_tools(context)

        assert set(tools) == READ_ONLY_TOOL_NAMES - set(RIPGREP_TOOL_NAMES)

        everything = FileSystem[None](root_dir=tmp_path, read_only=True, tools=FILE_SYSTEM_TOOL_NAMES)
        assert set(await everything.get_toolset().get_tools(context)) == READ_ONLY_TOOL_NAMES

    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_read_only_workspace_hides_write_tools(self, tmp_path: Path, anyio_backend: object) -> None:
        model = TestModel(call_tools=[])
        capabilities: list[AbstractCapability[None]] = [
            FileSystem[None](root_dir=tmp_path, tools=FILE_SYSTEM_TOOL_NAMES),
            LocalWorkspace[None](tmp_path, read_only=True),
        ]
        await Agent(model, deps_type=type(None), capabilities=capabilities).run('Inspect tools')
        assert model.last_model_request_parameters is not None
        assert {tool.name for tool in model.last_model_request_parameters.function_tools} == READ_ONLY_TOOL_NAMES

    @pytest.mark.parametrize('read_only', [True, False], ids=['read-only', 'filesystem-only'])
    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_ripgrep_tools_walk_files_without_commands(
        self, tmp_path: Path, anyio_backend: object, read_only: bool
    ) -> None:
        """Where `rg` cannot run, `grep` and `list_files` read the files, not the read-only refusal."""
        (tmp_path / 'notes.txt').write_text('needle\n')
        workspace: WorkspaceBackend = (
            ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
            if read_only
            else FilesystemOnlyWorkspace(tmp_path)
        )
        capability = FileSystem[None](root_dir=tmp_path, tools=FILE_SYSTEM_TOOL_NAMES)
        model = TestModel(call_tools=[])
        await Agent(model, deps_type=type(None), capabilities=[capability]).run('Inspect', workspace=workspace)
        assert model.last_model_request_parameters is not None
        names = {tool.name for tool in model.last_model_request_parameters.function_tools}
        assert {'search_files', 'find_files', *RIPGREP_TOOL_NAMES} <= names
        assert await call_tool(
            [capability], 'grep', {'pattern': 'NEEDLE', 'ignore_case': True}, workspace=workspace
        ) == ('[1 matching line in 1 file]\nnotes.txt:1:needle')
        assert await call_tool([capability], 'list_files', {'glob': '*.txt'}, workspace=workspace) == 'notes.txt'
        assert '`file_type` needs ripgrep' in await call_tool(
            [capability], 'grep', {'pattern': 'needle', 'file_type': 'py'}, workspace=workspace
        )
        assert 'context lines are unavailable' in await call_tool(
            [capability], 'grep', {'pattern': 'needle', 'context': 2}, workspace=workspace
        )

    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_read_only_refusal_is_a_failed_tool_result(self, tmp_path: Path, anyio_backend: object) -> None:
        """A mutation a read-only workspace refuses fails the call; it is not a permission retry."""
        capability = FileSystem[None](root_dir=tmp_path)
        # The environment refuses writes without advertising `read_only`, so the tools stay offered.
        calls: list[tuple[str, dict[str, object]]] = [
            ('write_file', {'path': 'new.txt', 'content': 'x'}),
            ('create_directory', {'path': 'made'}),
        ]
        for name, arguments in calls:
            result = await call_tool([capability], name, arguments, workspace=ReadOnlyMount(str(tmp_path)))
            assert result == READ_ONLY_FAILURE

        toolset = capability.get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        with pytest.raises(ToolFailed) as exc_info:
            await toolset.write_file(
                'new.txt', 'x', workspace=ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path)))
            )
        assert exc_info.value.message == READ_ONLY_FAILURE
        assert list(tmp_path.iterdir()) == []

    def test_search_files_description_returns_text_when_return_annotated(self) -> None:
        toolset = FileSystem().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        description = toolset.tools['search_files'].description

        assert description == (
            '<summary>Search file contents using a regular expression.</summary>\n'
            '<returns>\n'
            '<description>A count of matching lines and files, then the matching lines formatted as file:line_number:text,\n'
            'with paths relative to the working directory. A long line is cut to a window around its match.</description>\n'
            '</returns>'
        )

    def test_default_read_output_is_bounded(self) -> None:
        assert FileSystem().max_read_chars == 50_000
        assert FileSystem(max_read_chars=None).max_read_chars is None

    def test_deprecated_cwd_is_ignored(self) -> None:
        with pytest.warns(Warning, match='cwd'):
            assert FileSystem(cwd='elsewhere').root_dir is None

    def test_read_only_defaults(self) -> None:
        fs = FileSystem()
        assert '**/.git' in fs.read_only_patterns
        assert '**/.env' in fs.read_only_patterns

    def test_protected_patterns_is_a_deprecated_alias(self) -> None:
        with pytest.warns(
            HarnessDeprecationWarning, match=r'`FileSystem\(protected_patterns=\.\.\.\)` has been renamed'
        ):
            fs = FileSystem(protected_patterns=['*.lock'])
        assert fs.read_only_patterns == ['*.lock']
        assert replace(fs, read_only_patterns=[]).read_only_patterns == []

    def test_protected_patterns_with_read_only_patterns_rejected(self) -> None:
        with pytest.raises(TypeError, match='`protected_patterns` is its deprecated name'):
            FileSystem(read_only_patterns=['*.lock'], protected_patterns=['*.lock'])

    def test_toolset_protected_patterns_is_a_deprecated_alias(self) -> None:
        with pytest.warns(HarnessDeprecationWarning, match=r'`FileSystemToolset\(protected_patterns=\.\.\.\)`'):
            _toolset_with_patterns(None, ['*.lock'])
        with pytest.raises(TypeError, match='`protected_patterns` is its deprecated name'):
            _toolset_with_patterns([], ['*.lock'])

    def test_non_positive_max_read_lines_rejected(self) -> None:
        with pytest.raises(ValueError, match='max_read_lines must be a positive integer'):
            FileSystem(max_read_lines=0)
        with pytest.raises(ValueError, match='max_read_lines must be a positive integer'):
            FileSystem(max_read_lines=-1)

    def test_non_positive_max_list_results_rejected(self) -> None:
        with pytest.raises(ValueError, match='max_list_results must be a positive integer'):
            FileSystem(max_list_results=0)

    def test_non_positive_max_search_results_rejected(self) -> None:
        with pytest.raises(ValueError, match='max_search_results must be a positive integer'):
            FileSystem(max_search_results=0)

    def test_non_positive_max_find_results_rejected(self) -> None:
        with pytest.raises(ValueError, match='max_find_results must be a positive integer'):
            FileSystem(max_find_results=-1)

    def test_non_positive_max_image_side_rejected(self) -> None:
        assert FileSystem().max_image_side is None
        assert FileSystem(max_image_side=1024).max_image_side == 1024
        with pytest.raises(ValueError, match='max_image_side must be a positive integer'):
            FileSystem(max_image_side=0)

    @pytest.mark.parametrize('value', [0, True, '1000'])
    def test_invalid_max_media_bytes_rejected(self, value: object) -> None:
        assert FileSystem().max_media_bytes == 5_000_000
        with pytest.raises(ValueError, match=f'max_media_bytes must be a positive integer, got {value!r}'):
            FileSystem(max_media_bytes=value)  # pyright: ignore[reportArgumentType]

    def test_boolean_limits_rejected(self) -> None:
        # `bool` is an `int` subclass, so `True` would otherwise pass as a limit of 1.
        with pytest.raises(ValueError, match='max_read_lines must be a positive integer, got True'):
            FileSystem(max_read_lines=True)
        with pytest.raises(ValueError, match='max_retries must be a non-negative integer, got False'):
            FileSystem(max_retries=False)

    def test_non_integer_max_read_lines_rejected(self) -> None:
        # Runtime validation: dataclass annotations are advisory, so a string
        # slipped in from a config must be rejected, not propagated.
        with pytest.raises(ValueError, match='max_read_lines must be a positive integer'):
            FileSystem(max_read_lines='1000')  # type: ignore[arg-type]

    async def test_agent_integration(self, tmp_path: Path, anyio_backend: object, ws: LocalWorkspaceBackend) -> None:
        if str(anyio_backend) != 'asyncio':  # pragma: no cover -- only asyncio runs here
            pytest.skip('Agent.run requires asyncio event loop')
        (tmp_path / 'test.txt').write_text('hello agent\n')
        model = TestModel(custom_output_text='done', call_tools=[])
        agent: Agent[None, str] = Agent(model, capabilities=[FileSystem(root_dir=tmp_path)])
        result = await agent.run('read test.txt', workspace=ws)
        assert result.output == 'done'


class TestPatternCanonicalization:
    """Sec#3: patterns match the canonical path, and a leading `**/` also
    covers the repository root."""

    async def test_denied_pattern_not_bypassed_by_dot_segment(self, fs_root: Path, ws: LocalWorkspaceBackend) -> None:
        (fs_root / 'config').mkdir()
        (fs_root / 'config' / 'secret.txt').write_text('token\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=['config/secret.txt'],
            read_only_patterns=[],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        # A './' segment must not slip the file past its deny rule.
        with pytest.raises(ModelRetry, match='denied'):
            await ts.read_file('config/./secret.txt', workspace=ws)

    async def test_root_level_secrets_readable_but_protected_from_write(
        self, fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        (fs_root / 'secrets.yaml').write_text('api: PRIVATE KEY material\n')
        ts = FileSystemToolset(
            root_dir=fs_root,
            allowed_patterns=[],
            denied_patterns=[],
            read_only_patterns=['**/secrets*'],
            max_read_lines=2000,
            max_list_results=1000,
            max_search_results=1000,
            max_find_results=1000,
        )
        assert 'secrets.yaml:1:api: PRIVATE KEY material' in await ts.search_files('PRIVATE KEY', workspace=ws)
        with pytest.raises(ModelRetry, match='protected'):
            await ts.write_file('secrets.yaml', 'changed\n', workspace=ws)


def _assert_no_host_root(message: str, root: Path) -> None:
    """Fail if `message` contains the absolute workspace root."""
    assert str(root) not in message
    assert str(root.resolve()) not in message


class TestModelSafeRecoverableErrors:
    """OS-raised filesystem errors must not leak absolute host paths into `ModelRetry`."""

    async def test_write_through_file_names_the_parent(
        self, toolset: FileSystemToolset[None], fs_root: Path, ws: LocalWorkspaceBackend
    ) -> None:
        # The parent path 'hello.txt' exists as a file; the check names the
        # model's path, not the absolute host path the OS would report.
        with pytest.raises(ModelRetry, match=r"'hello.txt/nested' has a parent that is not a directory") as exc_info:
            await toolset.write_file('hello.txt/nested', 'x', workspace=ws)
        _assert_no_host_root(str(exc_info.value), fs_root)

    def test_outside_root_path_is_redacted(self, fs_root: Path) -> None:
        real_root = str(fs_root)
        outside = fs_root.parent / 'private' / 'secret.txt'
        error = FileNotFoundError(errno.ENOENT, 'No such file or directory', str(outside))
        message = _sanitize_recoverable_error(error, real_root)
        assert str(outside) not in message
        assert _OUTSIDE_WORKSPACE in message

    def test_relative_filename_is_preserved(self, fs_root: Path) -> None:
        real_root = str(fs_root)
        error = PermissionError(errno.EACCES, 'Permission denied', 'hello.txt')
        message = _sanitize_recoverable_error(error, real_root)
        assert message == f"[Errno {errno.EACCES}] Permission denied: 'hello.txt'"

    def test_non_path_filename_is_labeled(self, fs_root: Path) -> None:
        real_root = str(fs_root)
        error = OSError(errno.ENOENT, 'No such file or directory')
        error.filename = object()
        message = _sanitize_recoverable_error(error, real_root)
        assert _NOT_A_PATH in message

    def test_dot_segments_are_normalized(self, fs_root: Path) -> None:
        # Containment is textual, so a path spelled with `..` is normalized before it is compared.
        spelled = f'{fs_root}/subdir/../hello.txt'
        error = FileNotFoundError(errno.ENOENT, 'No such file or directory', spelled)
        message = _sanitize_recoverable_error(error, str(fs_root))
        assert str(fs_root) not in message
        assert "'hello.txt'" in message


class TestWorkspaceBackends:
    """Behavior that depends on what the attached workspace can do, or on how it fails."""

    async def test_shell_hides_tools_on_filesystem_only_workspace(self, fs_root: Path) -> None:
        shell: ShellToolset[None] = ShellToolset(
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10,
            max_output_chars=1000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ctx = RunContext[None](
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            prompt=None,
            messages=[],
            run_step=0,
            workspace=Workspace(FilesystemOnlyWorkspace(fs_root)),
        )
        assert await shell.get_tools(ctx) == {}

    async def test_filesystem_only_backend_serves_the_default_tools(self, fs_root: Path) -> None:
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        (fs_root / 'link.txt').symlink_to(fs_root / 'hello.txt')
        workspace = FilesystemOnlyWorkspace(fs_root)
        # Listings without sizes are completed with `stat`.
        assert 'hello.txt  (14 bytes)' in await toolset.list_directory('.', workspace=workspace)
        assert 'hello.txt' in await toolset.find_files('*.txt', workspace=workspace)
        assert 'Wrote' in await toolset.write_file('new.txt', 'new\n', workspace=workspace)
        # Without commands there is no `readlink`, so the symlink lines are left out.
        info = await toolset.file_info('link.txt', workspace=workspace)
        assert 'type: file' in info and 'symlink_target' not in info
        assert await toolset.create_directory('made', workspace=workspace) == 'Created directory: made'
        assert (fs_root / 'made').is_dir()

    async def test_filesystem_only_backend_lists_a_file_without_a_size(self, fs_root: Path) -> None:
        class NoSizes(FilesystemOnlyWorkspace):
            async def stat(self, path: str) -> FileEntry:
                return replace(await super().stat(path), size=None)

        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        assert 'hello.txt  (size unknown)' in await toolset.list_directory('.', workspace=NoSizes(fs_root))

    async def test_filesystem_only_backend_checks_paths_as_text(
        self, fs_root: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        # Without `realpath`, `..` is still refused but a symlink leading outside is not followed.
        outside = tmp_path_factory.mktemp('outside')
        (outside / 'secret.txt').write_text('secret\n')
        (fs_root / 'out').symlink_to(outside)
        toolset = FileSystem[None](root_dir=fs_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        workspace = FilesystemOnlyWorkspace(fs_root)
        with pytest.raises(ModelRetry):
            await toolset.read_file(f'../{outside.name}/secret.txt', workspace=workspace)
        assert 'secret' in await toolset.read_file('out/secret.txt', workspace=workspace)

    async def test_filesystem_only_backend_resolves_a_relative_root(self, fs_root: Path) -> None:
        # The default root is the workspace's working directory, asked of the backend itself.
        toolset = FileSystem[None]().get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        assert 'Hello, world!' in await toolset.read_file('hello.txt', workspace=FilesystemOnlyWorkspace(fs_root))

    async def test_failures_elsewhere_pass_through(self, toolset: FileSystemToolset[None], fs_root: Path) -> None:
        # The fake fails only on paths ending in `where`; everything else reaches the local disk.
        failing: dict[str, Exception] = {
            'write_bytes': OSError(errno.ENOSPC, 'No space'),
            'make_dir': OSError(errno.EROFS, 'Read-only'),
        }
        workspace = FailingWorkspace(fs_root, failing, where='/elsewhere')
        assert 'Wrote' in await toolset.write_file('passed.txt', 'ok\n', workspace=workspace)
        assert await toolset.create_directory('passed', workspace=workspace) == 'Created directory: passed'
        assert (fs_root / 'passed.txt').read_text() == 'ok\n' and (fs_root / 'passed').is_dir()

    async def test_unlistable_subdirectory_is_skipped(self, toolset: FileSystemToolset[None], fs_root: Path) -> None:
        workspace = FailingWorkspace(fs_root, {'list_dir': PermissionError(errno.EACCES, 'denied')}, where='/subdir')
        assert 'hello.txt' in await toolset.search_files('Hello', workspace=FilesystemOnlyWorkspace(workspace))
        assert (await toolset.find_files('**/*.py', workspace=workspace)).splitlines()[0] in (
            'No matches found.',
            '[1 hidden entries omitted; name a hidden path explicitly to include it]',
        )

    async def test_unresolvable_subdirectory_is_skipped(self, toolset: FileSystemToolset[None], fs_root: Path) -> None:
        workspace = FailingWorkspace(fs_root, {'realpath': PermissionError(errno.EACCES, 'denied')}, where='/subdir')
        assert 'hello.txt' in await toolset.find_files('**/*.txt', workspace=workspace)

    async def test_workspace_failure_resolving_a_subdirectory_is_reported(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        # Unlike an unresolvable subdirectory, a workspace failure is not skipped as one directory's problem.
        workspace = FailingWorkspace(fs_root, {'realpath': WorkspaceError('backend refused')}, where='/subdir')
        with pytest.raises(ToolFailed, match='backend refused'):
            await toolset.find_files('**/*.txt', workspace=workspace)

    @pytest.mark.parametrize('operation', ['realpath', 'read_bytes'])
    async def test_file_removed_while_it_is_read_is_not_found(
        self, toolset: FileSystemToolset[None], operation: str, fs_root: Path
    ) -> None:
        # The file goes after the tool named it: before a backend that resolves paths strictly
        # resolves it, or between the `stat` and the read.
        missing = FileNotFoundError(errno.ENOENT, 'No such file or directory')
        workspace = FailingWorkspace(fs_root, {operation: missing}, where='hello.txt')
        assert await toolset.read_file('hello.txt', workspace=workspace) == 'Path not found: hello.txt'
        assert await toolset.file_info('hello.txt', workspace=workspace) == 'Path not found: hello.txt'

    async def test_unlistable_search_root_is_recoverable(self, toolset: FileSystemToolset[None], fs_root: Path) -> None:
        workspace = FailingWorkspace(
            fs_root, {'list_dir': PermissionError(errno.EACCES, 'Permission denied')}, where='/subdir'
        )
        with pytest.raises(ModelRetry, match='Permission denied'):
            await toolset.search_files('x', path='subdir', workspace=FilesystemOnlyWorkspace(workspace))

    async def test_unreadable_file_is_skipped_by_search(self, toolset: FileSystemToolset[None], fs_root: Path) -> None:
        workspace = FailingWorkspace(
            fs_root, {'read_bytes': PermissionError(errno.EACCES, 'denied')}, where='hello.txt'
        )
        assert (await toolset.search_files('Hello', workspace=FilesystemOnlyWorkspace(workspace))).splitlines()[
            0
        ] == '[1 files skipped (too large or unreadable): hello.txt]'

    async def test_unavailable_workspace_during_a_search_read_is_reported(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        # A gone environment ends the search instead of counting the file as skipped.
        workspace = FailingWorkspace(
            fs_root, {'read_bytes': WorkspaceUnavailableError('sandbox was destroyed')}, where='hello.txt'
        )
        with pytest.raises(WorkspaceUnavailableError, match='sandbox was destroyed'):
            await toolset.search_files('Hello', workspace=FilesystemOnlyWorkspace(workspace))

    @pytest.mark.parametrize('operation', ['list_dir', 'read_bytes'])
    async def test_workspace_failure_during_a_walk_is_reported(
        self, toolset: FileSystemToolset[None], operation: str, fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(
            fs_root,
            {operation: WorkspaceError('backend refused')},
            where='nested.py' if operation == 'read_bytes' else '/subdir',
        )
        if operation == 'list_dir':
            with pytest.raises(ToolFailed, match='backend refused'):
                await toolset.search_files('x', workspace=FilesystemOnlyWorkspace(workspace))
        else:
            assert 'nested.py' in await toolset.search_files('x', workspace=FilesystemOnlyWorkspace(workspace))

    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_read_only_refusal_of_a_read_is_not_a_permission_retry(
        self, fs_root: Path, anyio_backend: object
    ) -> None:
        """`WorkspaceReadOnlyError` is a `PermissionError`; the announcement read must not treat it as one."""
        workspace = FailingWorkspace(fs_root, {'read_bytes': WorkspaceReadOnlyError('refused')}, where='hello.txt')
        result = await call_tool(
            [FileSystem[None](root_dir=fs_root)],
            'write_file',
            {'path': 'hello.txt', 'content': 'x'},
            workspace=workspace,
        )
        assert result == READ_ONLY_FAILURE
        assert (fs_root / 'hello.txt').read_text() == 'Hello, world!\n'

    async def test_directory_that_appears_as_a_file_while_created(
        self, toolset: FileSystemToolset[None], fs_root: Path
    ) -> None:
        workspace = FailingWorkspace(fs_root, {'make_dir': FileExistsError(errno.EEXIST, 'File exists')})
        with pytest.raises(ModelRetry, match="'made' exists and is not a directory"):
            await toolset.create_directory('made', workspace=workspace)

    async def test_write_below_a_file_names_the_parent(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        with pytest.raises(ModelRetry, match=r"'hello.txt/a/b' has a parent that is not a directory"):
            await toolset.write_file('hello.txt/a/b', 'x', workspace=ws)

    async def test_search_in_a_missing_path_finds_nothing(
        self, toolset: FileSystemToolset[None], ws: LocalWorkspaceBackend
    ) -> None:
        assert await toolset.search_files('x', path='missing', workspace=ws) == 'No matches found.'

    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_file_info_tool(self, fs_root: Path, anyio_backend: object, ws: LocalWorkspaceBackend) -> None:
        result = await call_tool([FileSystem[None](root_dir=fs_root)], 'file_info', {'path': 'hello.txt'}, workspace=ws)
        assert 'size: 14 bytes' in result


class TestWalkBounds:
    """A walk deduplicates symlink loops, while directory/entry caps still bound large trees."""

    @pytest.fixture
    def loop_root(self, tmp_path: Path) -> Path:
        (tmp_path / 'a.txt').write_text('needle\n')
        (tmp_path / 'loop1').symlink_to(tmp_path)
        (tmp_path / 'loop2').symlink_to(tmp_path)
        return tmp_path

    @pytest.mark.parametrize('cap', ['_MAX_WALK_DIRECTORIES', '_MAX_WALK_ENTRIES'])
    async def test_symlink_loop_walk_is_cut_short(
        self, loop_root: Path, monkeypatch: pytest.MonkeyPatch, cap: str, ws: LocalWorkspaceBackend
    ) -> None:
        for index in range(21):
            (loop_root / f'dir{index}').mkdir()
        monkeypatch.setattr(f'pydantic_ai_harness.file_system._toolset.{cap}', 20)
        toolset = FileSystem[None](root_dir=loop_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        found = await toolset.find_files('**/*.txt', workspace=FilesystemOnlyWorkspace(loop_root))
        assert found.splitlines()[0] == 'a.txt'
        assert found.splitlines()[-1].startswith('[... walk cut short after ')
        searched = await toolset.search_files('needle', workspace=FilesystemOnlyWorkspace(loop_root))
        assert searched.startswith('[at least ')
        assert searched.splitlines()[1] == 'a.txt:1:needle'
        assert searched.splitlines()[-1].startswith('[... walk cut short after ')

    async def test_default_caps_finish_a_symlink_loop(self, loop_root: Path, ws: LocalWorkspaceBackend) -> None:
        toolset = FileSystem[None](root_dir=loop_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        with anyio.fail_after(30):
            found = await toolset.find_files('**/*.txt', workspace=ws)
        assert found == 'a.txt'  # aliases are deduplicated without consuming the walk cap

    async def test_cut_walk_with_no_matches_still_says_so(
        self, loop_root: Path, monkeypatch: pytest.MonkeyPatch, ws: LocalWorkspaceBackend
    ) -> None:
        for index in range(6):
            (loop_root / f'dir{index}').mkdir()
        monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_WALK_DIRECTORIES', 5)
        toolset = FileSystem[None](root_dir=loop_root).get_toolset()
        assert isinstance(toolset, FileSystemToolset)
        result = await toolset.find_files('**/*.missing', workspace=ws)
        assert result.splitlines()[0] == 'No matches found.'
        assert result.splitlines()[1].startswith('[... walk cut short after ')

    @pytest.mark.parametrize('anyio_backend', ['asyncio'])  # Agent.run needs asyncio
    async def test_cut_walk_marks_the_event_truncated(
        self, loop_root: Path, anyio_backend: object, ws: LocalWorkspaceBackend
    ) -> None:
        seen: list[FilesSearchedEvent] = []

        class Recorder(AbstractCapability[None]):
            @on_event(FilesSearchedEvent)
            async def searched(self, ctx: RunContext[None], event: FilesSearchedEvent) -> None:
                seen.append(event)

        for index in range(6):
            (loop_root / f'dir{index}').mkdir()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr('pydantic_ai_harness.file_system._toolset._MAX_WALK_DIRECTORIES', 5)
            await call_tool(
                [FileSystem[None](root_dir=loop_root), Recorder()],
                'search_files',
                {'pattern': 'needle'},
                workspace=FilesystemOnlyWorkspace(loop_root),
            )
        assert [event.truncated for event in seen] == [True]


def _toolset_with_patterns(read_only: list[str] | None, protected: list[str]) -> FileSystemToolset[None]:
    return FileSystemToolset[None](
        allowed_patterns=[],
        denied_patterns=[],
        read_only_patterns=read_only,
        protected_patterns=protected,
        max_read_lines=1,
        max_list_results=1,
        max_search_results=1,
        max_find_results=1,
    )


class TestUsedAsAToolset:
    """The tools emit capability events, which core accepts only from a capability's tools."""

    @pytest.fixture
    def anyio_backend(self) -> str:
        # Agent.run needs asyncio.
        return 'asyncio'

    @pytest.mark.parametrize('prefix', [None, 'fs'])
    async def test_a_bare_toolset_points_to_the_capability(self, tmp_path: Path, prefix: str | None) -> None:
        (tmp_path / 'a.txt').write_text('a\n')
        toolset = FileSystem[object]().get_toolset()
        name = 'read_file' if prefix is None else f'{prefix}_read_file'

        def read(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            return ModelResponse(parts=[ToolCallPart(name, {'path': 'a.txt'})])

        agent = Agent(
            FunctionModel(read),
            capabilities=[LocalWorkspace(tmp_path)],
            toolsets=[toolset if prefix is None else toolset.prefixed(prefix)],
        )
        with pytest.raises(
            UserError, match=rf"The '{name}' tool .* Pass `capabilities=\[FileSystem\(\)\]` rather than its toolset"
        ):
            await agent.run('go')


class TestReadFileInARun:
    async def test_a_video_reaches_a_model_that_reads_video_in_the_tool_result(self, tmp_path: Path) -> None:
        mp4 = b'\x00\x00\x00\x18ftypisom\x00\x00\x02\x00'
        (tmp_path / 'demo.mp4').write_bytes(mp4)

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'demo.mp4'})])
            return ModelResponse(parts=[TextPart('seen')])

        agent = Agent(FunctionModel(model), capabilities=[LocalWorkspace(tmp_path), FileSystem[object]()])
        result = await agent.run('watch the demo')
        request = result.all_messages()[2]
        assert isinstance(request, ModelRequest)
        tool_return = request.parts[0]
        assert isinstance(tool_return, ToolReturnPart)
        assert tool_return.files == [BinaryContent(data=mp4, media_type='video/mp4')]

    async def test_a_file_the_model_cannot_read_becomes_a_note(self, tmp_path: Path) -> None:
        mp4 = b'\x00\x00\x00\x18ftypisom\x00\x00\x02\x00'
        (tmp_path / 'demo.mp4').write_bytes(mp4)
        sent: list[object] = []

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'demo.mp4'})])
            request = messages[-1]
            assert isinstance(request, ModelRequest)
            sent.extend(part.content for part in request.parts if isinstance(part, ToolReturnPart))
            return ModelResponse(parts=[TextPart('noted')])

        agent = Agent(
            FunctionModel(model, profile=ModelProfile(supports_video_input=False)),
            capabilities=[LocalWorkspace(tmp_path), FileSystem[object]()],
        )
        result = await agent.run('watch the demo')
        assert result.output == 'noted'
        [content] = sent
        assert content == [
            IsStr(regex=r'\[demo\.mp4 \| video/mp4 \| 16 bytes.*\]\n'),
            IsStr(regex=r'File .* \(video/mp4, 16 bytes\) was not sent: this model cannot read video\.'),
        ]

    async def test_an_image_reaches_the_model_in_the_tool_result(self, tmp_path: Path) -> None:
        png = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
        (tmp_path / 'chart.png').write_bytes(png)

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'chart.png'})])
            return ModelResponse(parts=[TextPart('seen')])

        agent = Agent(FunctionModel(model), capabilities=[LocalWorkspace(tmp_path), FileSystem[object]()])
        result = await agent.run('look at the chart')
        request = result.all_messages()[2]
        assert isinstance(request, ModelRequest)
        tool_return = request.parts[0]
        assert isinstance(tool_return, ToolReturnPart)
        content_hash = hashlib.sha256(png).hexdigest()[:12]
        assert tool_return.content == [
            f'[chart.png | image/png | {len(png)} bytes | hash:{content_hash}]\n',
            BinaryContent(data=png, media_type='image/png'),
        ]

    async def test_a_large_image_reaches_the_model_downscaled_to_max_image_side(self, tmp_path: Path) -> None:
        png = _encoded_image((1000, 500))
        (tmp_path / 'chart.png').write_bytes(png)

        def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if len(messages) == 1:
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'chart.png'})])
            return ModelResponse(parts=[TextPart('seen')])

        capabilities = [LocalWorkspace(tmp_path), FileSystem[object](max_image_side=256)]
        result = await Agent(FunctionModel(model), capabilities=capabilities).run('look at the chart')
        request = result.all_messages()[2]
        assert isinstance(request, ModelRequest)
        tool_return = request.parts[0]
        assert isinstance(tool_return, ToolReturnPart)
        [image] = tool_return.files
        assert isinstance(image, BinaryContent)
        assert _shown_size(image) == (256, 128)
        # The hash is of the file in the workspace, not of the downscaled copy.
        content_hash = hashlib.sha256(png).hexdigest()[:12]
        assert tool_return.content == [
            f'[chart.png | image/png | {len(png)} bytes | hash:{content_hash}]\n'
            'Shown downscaled from 1000x500 to 256x128 pixels.\n',
            image,
        ]


# Two of it sharing an id combine when the `Agent` is built: every restriction either states applies.


def _combined_file_system(*capabilities: AbstractCapability[None]) -> FileSystem[None]:
    [merged] = [leaf for leaf in combined_leaves(*capabilities) if isinstance(leaf, FileSystem)]
    return merged


def test_a_file_system_left_at_its_default_keeps_its_read_only_protection() -> None:
    """Lists that add up count as each instance applies them, defaults included."""
    merged = _combined_file_system(FileSystem(), FileSystem(read_only_patterns=['docs/**']))
    assert {'**/.git', '**/.env', 'docs/**'} <= set(merged.read_only_patterns)


def test_the_deprecated_read_only_name_is_stated_as_the_new_one() -> None:
    """Patterns stated through `protected_patterns` stay on their own root, as `read_only_patterns` do."""
    with pytest.warns(HarnessDeprecationWarning):
        old = FileSystem[None](protected_patterns=['docs/**'], root_dir='..')
    with pytest.raises(UserError, match='relative to their own `root_dir`'):
        _combined_file_system(FileSystem(), old)


def test_file_system_fields_conjoin() -> None:
    merged = _combined_file_system(
        FileSystem(
            allowed_patterns=['src/**'],
            denied_patterns=['a'],
            read_only_patterns=['r1'],
            max_read_lines=100,
            max_read_chars=None,
            max_image_side=512,
            max_retries=3,
            tools=['read_file', 'write_file'],
        ),
        FileSystem(
            allowed_patterns=['src/**'],
            denied_patterns=['b'],
            read_only_patterns=['r2'],
            max_search_results=10,
            read_only=True,
            content_hashes=False,
            tools=['read_file', 'grep'],
        ),
    )
    assert (list(merged.allowed_patterns), list(merged.denied_patterns), list(merged.read_only_patterns)) == (
        ['src/**'],
        ['a', 'b'],
        ['r1', 'r2'],
    )
    assert (merged.max_read_lines, merged.max_read_chars, merged.max_image_side, merged.max_search_results) == (
        100,
        None,
        512,
        10,
    )
    assert (merged.read_only, merged.content_hashes, merged.max_retries, list(merged.tools)) == (
        True,
        False,
        3,
        ['read_file'],
    )
    plain = _combined_file_system(FileSystem(), FileSystem())
    assert (list(plain.read_only_patterns), plain.tools, plain.max_list_results) == (
        list(FileSystem().read_only_patterns),
        FileSystem().tools,
        1000,
    )


def test_file_system_limits_conjoin() -> None:
    """The smaller limit wins, whichever instance states it; a stated `None` is unbounded."""
    first = FileSystem(
        max_read_lines=500,
        max_list_results=100,
        max_read_chars=None,
        max_image_side=512,
        max_media_bytes=1_000_000,
        max_line_chars=None,
    )
    second = FileSystem(
        max_read_lines=100, max_find_results=7, max_read_chars=10_000, max_media_bytes=5_000_000, max_line_chars=300
    )
    for pair in ((first, second), (second, first)):
        merged = _combined_file_system(*pair)
        assert (merged.max_read_lines, merged.max_list_results, merged.max_find_results) == (100, 100, 7)
        assert (merged.max_read_chars, merged.max_image_side, merged.max_media_bytes) == (10_000, 512, 1_000_000)
        assert merged.max_line_chars == 300
    # An instance that leaves a limit unstated does not bound it: a stated `None` stays unbounded.
    assert _combined_file_system(FileSystem(max_read_chars=None), FileSystem()).max_read_chars is None


def test_a_subclass_default_for_tools_survives_combining() -> None:
    """Instances leaving `tools` unstated keep their class's own default, which a subclass may restrict."""

    @dataclass
    class ReadOnlyTools(FileSystem[None]):
        tools: Sequence[str] = ('read_file',)

    assert list(_combined_file_system(ReadOnlyTools(), ReadOnlyTools()).tools) == ['read_file']


@pytest.mark.parametrize(
    ('roots', 'innermost'),
    [
        ((None, '/'), None),
        (('/', '.'), '.'),
        (('../..', '..', None), None),
        (('/', '/srv/app', '/srv/app/'), '/srv/app'),
    ],
)
def test_the_innermost_root_dir_wins(roots: tuple[str | None, ...], innermost: str | None) -> None:
    assert _combined_file_system(*(FileSystem[None](root_dir=root) for root in roots)).root_dir == innermost


@pytest.mark.parametrize(
    ('first', 'second', 'match'),
    [
        (FileSystem(allowed_patterns=['src/**']), FileSystem(allowed_patterns=['docs/**']), 'holds one list'),
        # Absolute roots compare only once the workspace resolves them, symlinks included.
        (FileSystem(root_dir='/srv/outer'), FileSystem(root_dir='/srv/outer/parent'), 'only be compared'),
        (FileSystem(), FileSystem(root_dir='/other'), 'only be compared'),
        (FileSystem(root_dir='/srv'), FileSystem(root_dir='..'), 'only be compared'),
        # `C:/` is the drive's root; `C:` is the drive's working directory, so neither contains the other.
        (FileSystem(root_dir='C:/'), FileSystem(root_dir='C:'), 'only be compared'),
        (FileSystem(root_dir='C:'), FileSystem(root_dir='C:/'), 'only be compared'),
        # `Path` drops the `./` of `./C:/..`, so the workspace gets `C:/..`, which Windows reads as the drive's root.
        (FileSystem(root_dir='./C:/..'), FileSystem(root_dir='..'), 'only be compared'),
        # `..\\../..` is `.` for POSIX, where `\\` is part of a name, but three levels up for Windows.
        (FileSystem(root_dir='..\\../..'), FileSystem(root_dir='..'), 'only be compared'),
        (FileSystem(root_dir='/', denied_patterns=['etc/**']), FileSystem(), 'relative to their own `root_dir`'),
        (FileSystem(tools=['read_file']), FileSystem(tools=['write_file']), 'no entry is in all of them'),
        (FileSystem(max_retries=1), FileSystem(max_retries=2), 'disagree on `max_retries`'),
    ],
)
def test_file_systems_that_cannot_conjoin_raise(first: FileSystem[None], second: FileSystem[None], match: str) -> None:
    with pytest.raises(UserError, match=match):
        _combined_file_system(first, second)


_ROOT_SPELLINGS: tuple[str | None, ...] = (
    None,
    '.',
    './',
    '.\\',
    '..',
    '../',
    '..//',
    '../..',
    '..\\..',
    '..\\../..',
    '..\\../../..',
    '/',
    'C:',
    'C:/',
    'C:\\',
    'C:/..',
    './C:/..',
    '//srv/..',
)
"""Root spellings a POSIX and a Windows workspace may read differently: separators, drives, trailing slashes."""

_POSIX_CWD = '/a/b/c/d/e'
_NT_CWD = 'C:\\a\\b\\c\\d\\e'


def _resolved_as(root: str | Path | None, platform: str) -> str:
    """Where a workspace on `platform` puts `root` from its working directory, as `_POSIX_CWD` or `_NT_CWD`."""
    spelling = '.' if root is None else Path(root).as_posix()
    if platform == 'posix':
        return posixpath.normpath(posixpath.join(_POSIX_CWD, spelling))
    return ntpath.normcase(ntpath.normpath(ntpath.join(_NT_CWD, spelling)))


def _contains(outer: str, inner: str, platform: str) -> bool:
    separator = '/' if platform == 'posix' else '\\'
    return inner == outer or inner.startswith(outer.rstrip(separator) + separator)


@pytest.mark.parametrize('platform', ['posix', 'nt'])
@pytest.mark.parametrize('second', _ROOT_SPELLINGS)
@pytest.mark.parametrize('first', _ROOT_SPELLINGS)
def test_combined_roots_resolve_alike_on_posix_and_windows_or_are_refused(
    first: str | None, second: str | None, platform: str
) -> None:
    """Every pair of roots either refuses to combine, or combines to the innermost root on both platforms.

    Three reviews each found one more spelling the two platforms read apart; this table is where a fourth would fail.
    `test_combined_roots_keep_every_roots_git_protection` checks that each root's protection survives.
    """
    try:
        merged = _combined_file_system(FileSystem(root_dir=first), FileSystem(root_dir=second))
    except UserError:
        return
    roots = [_resolved_as(root, platform) for root in (first, second)]
    cwd = _resolved_as(None, platform)
    if not all(_contains(root, cwd, platform) for root in roots):
        return  # The workspace refuses a root that doesn't contain its working directory when it resolves it.
    # Roots that both contain the working directory are nested, so the innermost is the longest.
    assert _resolved_as(merged.root_dir, platform) == max(roots, key=len)
    assert '**/.git' in merged.read_only_patterns


@pytest.mark.parametrize('second', _ROOT_SPELLINGS)
@pytest.mark.parametrize('first', _ROOT_SPELLINGS)
async def test_combined_roots_keep_every_roots_git_protection(
    first: str | None, second: str | None, tmp_path: Path
) -> None:
    """For each pair that combines, a write inside a `.git` directory right under either root is refused.

    The working directory is put inside that `.git`, so the write is within every root and only the protection that
    root's `**/.git` gives refuses it. A root above the temporary directory, like `/`, can't be given a `.git` there, so
    only the roots the table spells relative to the working directory are checked. Windows spellings are checked on a
    Windows workspace in `tests/harness/coder/test_windows.py`.
    """
    try:
        _combined_file_system(FileSystem(root_dir=first), FileSystem(root_dir=second))
    except UserError:
        return
    cwd = _resolved_as(None, 'posix')
    roots = [_resolved_as(root, 'posix') for root in (first, second)]
    if not all(_contains(root, cwd, 'posix') for root in roots):
        return
    levels = cwd.strip('/').split('/')
    for root in roots:
        depth = len(root.strip('/').split('/')) if root != '/' else 0
        if depth == 0:
            continue
        # The directory right under `root` on the way to the working directory is the `.git`, or, when `root` is the
        # working directory, one inside it.
        parts = [*levels[:depth], '.git', *levels[depth + 1 :]] if depth < len(levels) else [*levels]
        working_dir = tmp_path / root.replace('/', '_') / Path(*parts)
        path = 'probe.txt' if depth < len(levels) else '.git/probe.txt'
        (working_dir / path).parent.mkdir(parents=True, exist_ok=True)
        result = await call_tool(
            [FileSystem[None](root_dir=first), FileSystem[None](root_dir=second)],
            'write_file',
            {'path': path, 'content': 'x'},
            workspace=LocalWorkspaceBackend(working_dir),
        )
        assert 'is protected' in result, (root, result)
        assert not (working_dir / path).exists()


@dataclass
class _ToolsByPosition(FileSystem[None]):
    """A subclass that takes `tools` positionally, after `root_dir`, with its own `__init__`."""

    tools: Sequence[str] = DEFAULT_TOOL_NAMES


def test_a_subclass_that_takes_tools_positionally_keeps_its_tool_selection_when_combined() -> None:
    """Tools passed positionally to a subclass's own `__init__` are recorded as stated, so combining keeps them."""
    merged = _combined_file_system(_ToolsByPosition(), _ToolsByPosition(None, ['read_file']))
    assert list(merged.tools) == ['read_file']


class _ForwardsItsArguments(FileSystem[None]):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # pyright: ignore[reportArgumentType]


def test_positional_arguments_that_cannot_be_traced_to_fields_count_every_field_as_stated() -> None:
    """With `*args`, which field a positional argument sets can't be read, so combining keeps every field's narrower value.

    Had nothing been recorded, the other instance's wider `max_read_lines` would apply instead.
    """
    merged = _combined_file_system(_ForwardsItsArguments(None), _ForwardsItsArguments(max_read_lines=5000))
    assert merged.max_read_lines == 2000


@pytest.mark.parametrize(
    'roots',
    [('//srv/repo/..', '//srv/repo/'), ('//srv/repo/', '//srv/repo/..')],
)
def test_posix_double_slash_roots_are_not_read_as_windows_drives(roots: tuple[str, str]) -> None:
    """POSIX and Windows disagree on these roots, so combining them is refused rather than guessed at.

    For POSIX, `//srv/repo/..` is `//srv`, which contains `//srv/repo`; `ntpath` reads both as the share
    `//srv/repo`. The two platform spellings disagree on whether they are one directory, as in the tests above.
    """
    with pytest.raises(UserError, match='only be compared'):
        _combined_file_system(*(FileSystem[None](root_dir=root) for root in roots))


@pytest.mark.parametrize('order', ['wide_first', 'wide_last'])
async def test_a_wider_root_does_not_lift_the_read_only_protection_of_a_git_directory(
    tmp_path: Path, order: str
) -> None:
    """With the working directory inside `.git`, the default `**/.git` protection of `root_dir='..'` still holds."""
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'config').write_text('[core]\n')
    wide, narrow = FileSystem[None](root_dir='..'), FileSystem[None]()
    capabilities: list[AbstractCapability[None]] = [wide, narrow] if order == 'wide_first' else [narrow, wide]
    result = await call_tool(
        capabilities, 'write_file', {'path': 'config', 'content': 'x'}, workspace=LocalWorkspaceBackend(git)
    )
    assert (git / 'config').read_text() == '[core]\n', result
    assert 'protected' in str(result)


async def test_a_wider_root_read_only_protection_still_permits_reads_and_listings(tmp_path: Path) -> None:
    """The wider root's default `**/.git` protection is read-only: it blocks writes (see above), not reads or walks."""
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'config').write_text('[core]\n')
    (git / 'sub').mkdir()
    (git / 'sub' / 'inner.txt').write_text('x')
    combined = _combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]())
    assert combined.root_dir is None
    read = await call_tool([combined], 'read_file', {'path': 'config'}, workspace=LocalWorkspaceBackend(git))
    assert '[core]' in str(read)
    found = await call_tool([combined], 'find_files', {'pattern': '**/*.txt'}, workspace=LocalWorkspaceBackend(git))
    assert 'inner.txt' in str(found)


async def test_a_protection_matching_under_both_roots_applies(tmp_path: Path) -> None:
    (tmp_path / '.env').write_text('SECRET=1\n')
    combined = _combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]())
    result = await call_tool(
        [combined], 'write_file', {'path': '.env', 'content': 'x'}, workspace=LocalWorkspaceBackend(tmp_path)
    )
    assert (tmp_path / '.env').read_text() == 'SECRET=1\n', result
    assert 'protected' in str(result)


async def test_the_innermost_root_alone_still_writes_ordinary_files(tmp_path: Path) -> None:
    sub = tmp_path / 'sub'
    sub.mkdir()
    combined = _combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]())
    await call_tool([combined], 'write_file', {'path': 'a.txt', 'content': 'x'}, workspace=LocalWorkspaceBackend(sub))
    assert (sub / 'a.txt').read_text() == 'x'


async def test_a_combined_filesystem_that_was_itself_combined_keeps_every_original(tmp_path: Path) -> None:
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'config').write_text('[core]\n')
    inner = _combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]())
    combined = _combined_file_system(inner, FileSystem[None](root_dir='/'))
    result = await call_tool(
        [combined], 'write_file', {'path': 'config', 'content': 'x'}, workspace=LocalWorkspaceBackend(git)
    )
    assert (git / 'config').read_text() == '[core]\n', result


async def test_a_copy_of_a_combined_filesystem_keeps_the_wider_roots_protection(tmp_path: Path) -> None:
    """`dataclasses.replace`, which capabilities use to make adjusted copies, keeps what `combine` recorded."""
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'config').write_text('[core]\n')
    combined = replace(_combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]()), max_read_lines=10)
    result = await call_tool(
        [combined], 'write_file', {'path': 'config', 'content': 'x'}, workspace=LocalWorkspaceBackend(git)
    )
    assert (git / 'config').read_text() == '[core]\n', result


def test_what_combine_records_stays_off_the_signature_and_the_spec_schema() -> None:
    """The roots and patterns `combine` keeps are internal: a user or a spec can't pass them to `FileSystem`."""
    assert '_also_within' not in inspect.signature(FileSystem).parameters
    schema = AgentSpec.model_json_schema_with_capabilities([FileSystem])
    assert list(schema['$defs']['spec_params_FileSystem']['properties']) == snapshot(
        [
            'root_dir',
            'id',
            'description',
            'defer_loading',
            'working_dir',
            'cwd',
            'allowed_patterns',
            'denied_patterns',
            'read_only_patterns',
            'max_read_lines',
            'max_read_chars',
            'max_line_chars',
            'max_image_side',
            'max_media_bytes',
            'max_list_results',
            'max_search_results',
            'max_find_results',
            'read_only',
            'content_hashes',
            'tools',
            'max_retries',
            'protected_patterns',
        ]
    )


@pytest.mark.parametrize('order', [1, -1])
def test_unc_roots_that_posix_and_windows_normalize_differently_raise(order: int) -> None:
    """`//srv/share/../share` is the share itself for POSIX but a directory inside it on Windows."""
    roots = ['//srv/share/', '//srv/share/../share'][::order]
    with pytest.raises(UserError, match='only be compared'):
        _combined_file_system(*(FileSystem[None](root_dir=root) for root in roots))


@pytest.mark.parametrize('order', [1, -1])
def test_drive_letter_roots_that_a_posix_workspace_resolves_differently_raise(order: int) -> None:
    """`C:/..` and `C:/../..` are one directory for Windows but the working directory and its parent for POSIX."""
    roots = ['C:/..', 'C:/../..'][::order]
    with pytest.raises(UserError, match='only be compared'):
        _combined_file_system(*(FileSystem[None](root_dir=root) for root in roots))


def test_plainly_equal_posix_roots_still_merge() -> None:
    combined = _combined_file_system(FileSystem[None](root_dir='/srv/repo'), FileSystem[None](root_dir='/srv/repo/'))
    assert combined.root_dir in ('/srv/repo', '/srv/repo/')


class _SymlinkedWorkingDirBackend(LocalWorkspaceBackend):
    """A backend that reports its working directory through a symlink, against the protocol's contract."""

    def __init__(self, working_dir: Path, spelling: Path) -> None:
        super().__init__(working_dir)
        self._spelling = spelling

    async def working_dir(self) -> str:
        return str(self._spelling)


async def test_a_wider_root_that_does_not_contain_the_real_working_directory_still_rejects_it(tmp_path: Path) -> None:
    """The wider `root_dir='..'` alone rejects a working directory that is a symlink out of it, so combining must too."""
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    (elsewhere / 'a.txt').write_text('hi\n')
    (tmp_path / 'project').mkdir()
    link = tmp_path / 'project' / 'link'
    link.symlink_to(elsewhere)
    backend = _SymlinkedWorkingDirBackend(elsewhere, link)
    wide = FileSystem[None](root_dir='..')
    for capabilities in ([wide], [wide, FileSystem[None]()]):
        with pytest.raises(UserError, match='outside root_dir'):
            await call_tool(capabilities, 'read_file', {'path': 'a.txt'}, workspace=backend)


async def test_copying_a_combined_filesystem_keeps_the_wider_roots_protections(tmp_path: Path) -> None:
    git = tmp_path / '.git'
    git.mkdir()
    (git / 'config').write_text('[core]\n')
    combined = _combined_file_system(FileSystem[None](root_dir='..'), FileSystem[None]())
    for copy in (
        dataclasses.replace(combined, max_read_lines=100),
        combined.with_authority('user'),
    ):
        result = await call_tool(
            [copy], 'write_file', {'path': 'config', 'content': 'x'}, workspace=LocalWorkspaceBackend(git)
        )
        assert (git / 'config').read_text() == '[core]\n', result
