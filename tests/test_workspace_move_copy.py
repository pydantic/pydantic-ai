"""`Workspace.move` and `Workspace.copy`: the backend's own, or built from its file methods.

Not VCR tests: nothing here talks to a model provider. Most tests run each way over a real directory (the local
backend's own, and built from a commands-only or a filesystem-only backend's file methods), so all three agree on
what lands where and what they refuse.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Literal

import pytest

from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceReadOnlyError,
    WrapperWorkspace,
)

from .conftest import IsStr
from .workspace_fakes import FakeWorkspace, FilesystemOnlyWorkspaceBackend, RunOnlyWorkspaceBackend

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')

Mode = Literal['native', 'commands-only', 'filesystem-only']
modes = pytest.mark.parametrize('mode', ['native', 'commands-only', 'filesystem-only'])


def _workspace(root: Path, mode: Mode) -> Workspace:
    backend = LocalWorkspaceBackend(root)
    if mode == 'native':
        return Workspace(backend)
    if mode == 'commands-only':
        return Workspace(RunOnlyWorkspaceBackend(backend))
    return Workspace(FilesystemOnlyWorkspaceBackend(backend))


def _tree(root: Path) -> dict[str, str | None]:
    """Every entry under `root`, hidden ones included, with a file's text and `None` for a directory."""
    return {
        path.relative_to(root).as_posix(): path.read_text() if path.is_file() else None
        for path in sorted(root.rglob('*'))
    }


@modes
async def test_move_renames_a_file_into_new_parents_and_replaces_a_file(tmp_path: Path, mode: Mode) -> None:
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'b.txt').write_text('old')
    workspace = _workspace(tmp_path, mode)

    await workspace.move('a.txt', 'new/dir/a.txt')
    assert _tree(tmp_path) == {'b.txt': 'old', 'new': None, 'new/dir': None, 'new/dir/a.txt': 'a'}

    await workspace.move('new/dir/a.txt', 'b.txt')
    assert _tree(tmp_path) == {'b.txt': 'a', 'new': None, 'new/dir': None}


@modes
async def test_move_a_directory_tree(tmp_path: Path, mode: Mode) -> None:
    (tmp_path / 'src' / 'sub').mkdir(parents=True)
    (tmp_path / 'src' / 'top.txt').write_text('top')
    (tmp_path / 'src' / 'sub' / 'deep.txt').write_text('deep')

    await _workspace(tmp_path, mode).move('src', 'dst')

    assert _tree(tmp_path) == {'dst': None, 'dst/sub': None, 'dst/sub/deep.txt': 'deep', 'dst/top.txt': 'top'}


@modes
async def test_copy_a_file_replacing_a_file(tmp_path: Path, mode: Mode) -> None:
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'b.txt').write_text('old')
    workspace = _workspace(tmp_path, mode)

    await workspace.copy('a.txt', 'b.txt')
    await workspace.copy('a.txt', 'new/c.txt')

    assert _tree(tmp_path) == {'a.txt': 'a', 'b.txt': 'a', 'new': None, 'new/c.txt': 'a'}


@modes
async def test_copy_a_directory_tree(tmp_path: Path, mode: Mode) -> None:
    (tmp_path / 'src' / 'sub').mkdir(parents=True)
    (tmp_path / 'src' / 'top.txt').write_text('top')
    (tmp_path / 'src' / 'sub' / 'deep.txt').write_text('deep')

    await _workspace(tmp_path, mode).copy('src', 'out/dst')

    assert _tree(tmp_path) == {
        'out': None,
        'out/dst': None,
        'out/dst/sub': None,
        'out/dst/sub/deep.txt': 'deep',
        'out/dst/top.txt': 'top',
        'src': None,
        'src/sub': None,
        'src/sub/deep.txt': 'deep',
        'src/top.txt': 'top',
    }


@modes
async def test_move_and_copy_refuse_what_they_never_do(tmp_path: Path, mode: Mode) -> None:
    (tmp_path / 'dir' / 'sub').mkdir(parents=True)
    (tmp_path / 'file.txt').write_text('f')
    workspace = _workspace(tmp_path, mode)
    before = _tree(tmp_path)

    for operation in (workspace.move, workspace.copy):
        with pytest.raises(FileNotFoundError):
            await operation('missing.txt', 'x.txt')
        for root in ('.', '..'):
            with pytest.raises(ValueError, match='workspace root or its ancestor'):
                await operation(root, 'elsewhere')
        with pytest.raises(ValueError, match='onto or into itself'):
            await operation('dir', 'dir/sub/inner')
        with pytest.raises(ValueError, match='onto or into itself'):
            await operation('file.txt', 'file.txt')
        # The destination is the new path, never a directory to put the source in.
        with pytest.raises(IsADirectoryError):
            await operation('file.txt', 'dir')
        with pytest.raises(NotADirectoryError):
            await operation('dir', 'file.txt')

    assert _tree(tmp_path) == before


async def test_local_move_and_copy_keep_a_symlink_a_symlink(tmp_path: Path) -> None:
    (tmp_path / 'target.txt').write_text('t')
    (tmp_path / 'link').symlink_to('target.txt')
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))

    await workspace.copy('link', 'copied')
    await workspace.move('link', 'moved')

    assert [os.readlink(tmp_path / name) for name in ('copied', 'moved')] == ['target.txt', 'target.txt']
    assert not (tmp_path / 'link').is_symlink()


async def test_local_copy_onto_a_link_to_its_source_replaces_the_link(tmp_path: Path) -> None:
    """Both paths lead to one file, so the backend takes one lock for them, not the same lock twice."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'link').symlink_to('a.txt')

    await Workspace(LocalWorkspaceBackend(tmp_path)).copy('a.txt', 'link')

    assert not (tmp_path / 'link').is_symlink()
    assert _tree(tmp_path) == {'a.txt': 'a', 'link': 'a'}


async def test_local_move_falls_back_to_shutil_move_across_filesystems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'a.txt').write_text('a')

    def cross_device(src: str, dst: str) -> None:
        raise OSError(errno.EXDEV, 'Invalid cross-device link')

    monkeypatch.setattr(os, 'replace', cross_device)
    await Workspace(LocalWorkspaceBackend(tmp_path)).move('a.txt', 'b.txt')

    assert _tree(tmp_path) == {'b.txt': 'a'}


async def test_local_backend_move_raises_for_a_missing_source(tmp_path: Path) -> None:
    backend = LocalWorkspaceBackend(tmp_path)

    with pytest.raises(FileNotFoundError):
        await backend.move(str(tmp_path / 'missing.txt'), str(tmp_path / 'b.txt'))


@pytest.mark.parametrize('source', ['file.txt', 'dir'])
async def test_local_copy_leaves_no_partial_copy_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    (tmp_path / 'file.txt').write_text('f')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')
    before = _tree(tmp_path)

    def refuse(src: str, dst: str) -> None:
        raise PermissionError(errno.EACCES, 'Permission denied', dst)

    monkeypatch.setattr(os, 'replace', refuse)
    with pytest.raises(PermissionError):
        await Workspace(LocalWorkspaceBackend(tmp_path)).copy(source, 'copy')

    assert _tree(tmp_path) == before


async def test_composed_move_and_copy_replace_a_symlink_rather_than_its_target(tmp_path: Path) -> None:
    """Otherwise moving `a.txt` onto a link to it would write through the link and then delete the only copy."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'b.txt').write_text('b')
    (tmp_path / 'to_a').symlink_to('a.txt')
    (tmp_path / 'to_b').symlink_to('b.txt')
    workspace = _workspace(tmp_path, 'commands-only')

    await workspace.copy('a.txt', 'to_b')
    await workspace.move('a.txt', 'to_a')

    assert not (tmp_path / 'to_a').is_symlink()
    assert not (tmp_path / 'to_b').is_symlink()
    assert _tree(tmp_path) == {'b.txt': 'b', 'to_a': 'a', 'to_b': 'a'}


async def test_composed_copy_refuses_a_symlinked_directory_in_the_tree(tmp_path: Path) -> None:
    """`src/loop` leads back to `src`, so copying what it leads to would never end."""
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'loop').symlink_to('.')

    with pytest.raises(OSError, match='a symlink to a directory'):
        await _workspace(tmp_path, 'commands-only').copy('src', 'dst')

    assert os.path.islink(tmp_path / 'src' / 'loop')


async def test_composed_copy_refuses_a_symlinked_source_into_its_own_target(tmp_path: Path) -> None:
    """`link` leads to `src`, so copying it into `src/out` would copy `out` into itself at every level."""
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'a.bin').write_text('a')
    (tmp_path / 'link').symlink_to('src')
    workspace = _workspace(tmp_path, 'commands-only')

    with pytest.raises(ValueError, match=r"cannot copy '.*link' into itself"):
        await workspace.copy('link', 'src/out')
    with pytest.raises(ValueError, match=r"cannot copy '.*link' into itself"):
        await workspace.move('link', 'src/out')

    assert not (tmp_path / 'src' / 'out').exists()
    assert (tmp_path / 'link').is_symlink()


async def test_a_backend_with_commands_moves_and_copies_without_running_one() -> None:
    """A file operation never becomes a command, which a sandbox or a command approval policy would see."""
    backend = FakeWorkspace('commands', {'/workspace/a.txt': b'a'})
    workspace = Workspace(backend)

    await workspace.copy('a.txt', 'b.txt')
    await workspace.move('a.txt', 'c.txt')

    assert backend.files == {'/workspace/b.txt': b'a', '/workspace/c.txt': b'a'}
    assert backend.commands == []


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


async def test_composed_copy_moves_each_file_into_place_when_the_backend_can_move() -> None:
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
    assert backend.moves == [
        (IsStr(regex=r'/workspace/dst/\.pydantic-ai-\w+\.tmp'), '/workspace/dst/a.txt'),
        (IsStr(regex=r'/workspace/dst/sub/\.pydantic-ai-\w+\.tmp'), '/workspace/dst/sub/b.txt'),
    ]

    # A move is the backend's own.
    backend.moves.clear()
    await workspace.move('dst/a.txt', 'moved.txt')
    assert backend.moves == [('/workspace/dst/a.txt', '/workspace/moved.txt')]


async def test_composed_copy_removes_its_partial_copy_when_the_move_fails() -> None:
    inner = FakeWorkspace('failing', {'/workspace/a.txt': b'a'})

    with pytest.raises(PermissionError):
        await Workspace(_MovingBackend(inner, fail=True)).copy('a.txt', 'b.txt')

    assert inner.files == {'/workspace/a.txt': b'a'}


async def test_a_plain_wrapper_uses_the_backends_own_move() -> None:
    inner = FakeWorkspace('wrapped', {'/workspace/a.txt': b'a'})
    backend = _MovingBackend(inner)

    await WrapperWorkspace(Workspace(backend)).move('a.txt', 'b.txt')

    assert backend.moves == [('/workspace/a.txt', '/workspace/b.txt')]
    assert inner.files == {'/workspace/b.txt': b'a'}


async def test_a_wrapper_overriding_file_methods_gets_move_and_copy_through_them(tmp_path: Path) -> None:
    """The wrapped workspace's own move and copy would skip the wrapper's `write_bytes`, and with it its policy."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')

    class NoWrites(WrapperWorkspace):
        async def write_bytes(self, path: str, data: bytes) -> None:
            raise WorkspaceReadOnlyError(f'no writes to {path!r}')

    blocked = NoWrites(Workspace(LocalWorkspaceBackend(tmp_path)))
    for operation in (blocked.move, blocked.copy, Workspace(blocked).move, Workspace(blocked).copy):
        with pytest.raises(WorkspaceReadOnlyError, match='no writes'):
            await operation('a.txt', 'b.txt')
    assert _tree(tmp_path) == {'a.txt': 'a', 'dir': None, 'dir/x.txt': 'x'}

    class LoggedWrites(WrapperWorkspace):
        def __init__(self, wrapped: Workspace) -> None:
            super().__init__(wrapped)
            self.writes: list[str] = []

        async def write_bytes(self, path: str, data: bytes) -> None:
            self.writes.append(path)
            await self.wrapped.write_bytes(path, data)

    logged = LoggedWrites(Workspace(LocalWorkspaceBackend(tmp_path)))
    await logged.copy('dir', 'copied')
    await logged.move('a.txt', 'b.txt')

    root = tmp_path.resolve()
    assert logged.writes == [str(root / 'copied' / 'x.txt'), str(root / 'b.txt')]
    assert _tree(tmp_path) == {'b.txt': 'a', 'copied': None, 'copied/x.txt': 'x', 'dir': None, 'dir/x.txt': 'x'}
