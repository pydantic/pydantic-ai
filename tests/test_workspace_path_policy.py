"""`PathPolicyWorkspace` against a real local directory: no model request is made, so these are not VCR tests."""

from __future__ import annotations

import ntpath
import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from pydantic_ai import UserError
from pydantic_ai.workspaces import (
    AuthorityWorkspace,
    FileEntry,
    LocalWorkspaceBackend,
    PathPolicyWorkspace,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceReadOnlyError,
)

from .test_workspace import FakeWindowsBackend

posix_only = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    (root / 'src' / 'pkg').mkdir(parents=True)
    (root / 'src' / 'pkg' / 'app.py').write_text('app')
    (root / 'src' / 'notes.txt').write_text('notes')
    (root / 'secrets').mkdir()
    (root / 'secrets' / 'key.pem').write_text('key')
    (root / '.env').write_text('TOKEN=1')
    (root / 'vendor').mkdir()
    (root / 'vendor' / 'lib.py').write_text('lib')
    return root


def _policy(root: Path, **patterns: tuple[str, ...]) -> PathPolicyWorkspace:
    return PathPolicyWorkspace(Workspace(LocalWorkspaceBackend(root)), **patterns)


@posix_only
async def test_denied_paths_are_hidden_and_refused(root: Path) -> None:
    workspace = _policy(root, denied_patterns=('secrets', '**/.ENV'))

    assert sorted(entry.name for entry in await workspace.list_dir('.')) == ['src', 'vendor']
    assert not await workspace.exists('.env')
    assert not await workspace.exists('secrets/key.pem')
    assert not await workspace.exists('src/missing.py')
    assert await workspace.exists('src/notes.txt')
    for denied in ('.env', 'secrets/key.pem', 'secrets/new.pem'):
        with pytest.raises(PermissionError, match='denied by pattern'):
            await workspace.read_bytes(denied)
        with pytest.raises(PermissionError, match='denied by pattern'):
            await workspace.write_bytes(denied, b'x')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.stat('secrets')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.list_dir('secrets')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.make_dir('secrets/more')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.remove('secrets')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes(str(root / '.env'))
    (root.parent / '.env').write_text('TOKEN=2')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes(str(root.parent / '.env'))

    assert await workspace.read_bytes('src/notes.txt') == b'notes'
    assert (await workspace.stat('src/notes.txt')).size == 5
    await workspace.write_bytes('src/new.txt', b'new')
    assert (root / 'src' / 'new.txt').read_text() == 'new'
    await workspace.remove('src/new.txt')
    assert not (root / 'src' / 'new.txt').exists()
    await workspace.make_dir('src/build')
    assert (root / 'src' / 'build').is_dir()
    with pytest.raises(FileNotFoundError):
        await workspace.remove('src/missing.py')
    assert (root / '.env').read_text() == 'TOKEN=1'
    assert (root / 'secrets' / 'key.pem').read_text() == 'key'


@posix_only
async def test_a_link_to_a_denied_path_is_refused(root: Path) -> None:
    (root / 'src' / 'innocent.txt').symlink_to(root / 'secrets' / 'key.pem')
    (root / 'src' / 'hidden').symlink_to(root / 'secrets')
    workspace = _policy(root, denied_patterns=('secrets',))

    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes('src/innocent.txt')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes('src/hidden/key.pem')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.list_dir('src/hidden')
    assert not await workspace.exists('src/innocent.txt')


@posix_only
async def test_only_allowed_files_are_seen(root: Path) -> None:
    workspace = _policy(root, allowed_patterns=('src/**/*.py',))
    with pytest.raises(PermissionError, match=r"'/src/x\.py' does not match any allowed pattern"):
        await workspace.read_bytes('/src/x.py')

    assert sorted(entry.name for entry in await workspace.list_dir('.')) == ['secrets', 'src', 'vendor']
    assert [entry.name for entry in await workspace.list_dir('src')] == ['pkg']
    assert await workspace.read_bytes('src/pkg/app.py') == b'app'
    assert await workspace.exists('src')
    assert await workspace.exists('src/pkg/app.py')
    assert not await workspace.exists('src/notes.txt')
    assert (await workspace.stat('src')).is_dir
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.read_bytes('src/notes.txt')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.stat('src/notes.txt')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.stat('src/missing.md')
    # A path below a file is refused too, so `stat` doesn't tell that the file exists.
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.stat('src/notes.txt/x')
    with pytest.raises(FileNotFoundError):
        await workspace.stat('src/pkg/missing.py')
    # Listing a file or a missing path is refused alike outside `allowed`, so it doesn't tell which exist.
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.list_dir('src/notes.txt')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.list_dir('src/missing.md')
    with pytest.raises(NotADirectoryError):
        await workspace.list_dir('src/pkg/app.py')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.write_bytes('src/notes.md', b'x')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.read_bytes(str(root.parent / 'outside.py'))
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.remove('src')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.remove('src/notes.txt')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.remove('src/missing.md')
    assert (root / 'src' / 'notes.txt').exists()
    (root / 'src' / 'pkg' / 'docs_link').symlink_to(root / 'vendor')
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await workspace.remove('src/pkg/docs_link')
    assert sorted(path.name for path in (root / 'src' / 'pkg').iterdir()) == ['app.py', 'docs_link']
    (root / 'src' / 'empty').mkdir()
    for make_or_remove in (workspace.make_dir('build/out'), workspace.remove('src/empty')):
        with pytest.raises(PermissionError, match='does not match any allowed pattern'):
            await make_or_remove
    assert (root / 'src' / 'empty').is_dir()
    assert not (root / 'build').exists()
    await workspace.write_bytes('src/pkg/new.py', b'new')
    await workspace.remove('src/pkg/new.py')
    assert not (root / 'src' / 'pkg' / 'new.py').exists()


@posix_only
async def test_read_only_paths_can_be_read_but_not_changed(root: Path) -> None:
    workspace = _policy(root, read_only_patterns=('vendor',))

    assert await workspace.read_bytes('vendor/lib.py') == b'lib'
    assert [entry.name for entry in await workspace.list_dir('vendor')] == ['lib.py']
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.write_bytes('vendor/lib.py', b'x')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.make_dir('vendor/sub')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.remove('vendor/lib.py')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.remove('.')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.move('vendor/lib.py', 'src/lib.py')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.copy('src/notes.txt', 'vendor/notes.txt')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.move('src', 'vendor/src')
    assert (root / 'vendor' / 'lib.py').read_text() == 'lib'
    assert not (root / 'vendor' / 'notes.txt').exists()

    await workspace.copy('vendor/lib.py', 'src/lib.py')
    assert (root / 'src' / 'lib.py').read_text() == 'lib'


@posix_only
async def test_moving_or_copying_a_directory_checks_every_path_under_it(root: Path) -> None:
    (root / 'src' / 'pkg' / 'link').symlink_to(root / 'vendor')
    workspace = _policy(root, denied_patterns=('**/app.py',))

    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.move('src', 'moved')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.copy('src', 'copied')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.remove('src/pkg')
    assert (root / 'src' / 'pkg' / 'app.py').exists()
    assert not (root / 'moved').exists()
    assert not (root / 'copied').exists()

    (root / 'docs').mkdir()
    (root / 'docs' / 'key-link').symlink_to(root / 'secrets' / 'key.pem')
    hides_secrets = _policy(root, denied_patterns=('secrets',))
    with pytest.raises(PermissionError, match='denied by pattern'):
        await hides_secrets.copy('docs', 'docs2')
    with pytest.raises(PermissionError, match='denied by pattern'):
        await hides_secrets.move('docs', 'docs2')
    assert not (root / 'docs2').exists()
    with pytest.raises(PermissionError, match='denied by pattern'):
        await hides_secrets.remove('docs')
    assert (root / 'docs' / 'key-link').is_symlink()
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await _policy(root, read_only_patterns=('secrets',)).remove('docs')
    (root / 'docs' / 'key-link').unlink()
    (root / 'docs' / 'lib-link').symlink_to(root / 'vendor' / 'lib.py')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await _policy(root, read_only_patterns=('vendor',)).move('docs', 'docs2')
    assert (root / 'docs' / 'lib-link').is_symlink()
    await _policy(root, read_only_patterns=('vendor',)).copy('docs', 'docs2')
    await hides_secrets.remove('docs')

    read_only_target = _policy(root, read_only_patterns=('backup/pkg/*.py',))
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await read_only_target.copy('src', 'backup')
    assert not (root / 'backup').exists()

    read_only_inside = _policy(root, read_only_patterns=('src/pkg/app.py',))
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await read_only_inside.move('src', 'moved')
    assert (root / 'src' / 'pkg' / 'app.py').exists()
    await read_only_inside.copy('src', 'copied')
    assert (root / 'copied' / 'pkg' / 'app.py').read_text() == 'app'

    await read_only_target.move('vendor', 'third_party')
    assert (root / 'third_party' / 'lib.py').read_text() == 'lib'

    (root / 'src' / 'vendor_link').symlink_to(root / 'third_party')
    only_src = _policy(root, allowed_patterns=('src/**',))
    with pytest.raises(PermissionError, match='does not match any allowed pattern'):
        await only_src.copy('src/vendor_link', 'src/copied')
    assert not (root / 'src' / 'copied').exists()


@posix_only
async def test_commands_are_refused_while_any_pattern_is_set(root: Path) -> None:
    workspace = _policy(root, read_only_patterns=('vendor',))
    with pytest.raises(PermissionError, match='runs no commands'):
        await workspace.run('cat .env', shell=True)

    unrestricted = _policy(root)
    assert (await unrestricted.run('cat src/notes.txt', shell=True)).stdout == 'notes'


@posix_only
async def test_composes_with_the_other_wrappers(root: Path) -> None:
    workspace = AuthorityWorkspace(_policy(root, denied_patterns=('secrets',)), authority='user')
    assert workspace.authority == 'user'
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes('secrets/key.pem')
    assert await workspace.read_bytes('src/notes.txt') == b'notes'

    read_only = ReadOnlyWorkspace(_policy(root, denied_patterns=('secrets',)))
    assert sorted(entry.name for entry in await read_only.list_dir('.')) == ['.env', 'src', 'vendor']
    with pytest.raises(WorkspaceReadOnlyError):
        await read_only.write_bytes('src/notes.txt', b'x')

    inside = PathPolicyWorkspace(
        ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(root))), denied_patterns=('secrets',)
    )
    assert inside.read_only
    assert not await inside.exists('secrets/key.pem')


@posix_only
def test_patterns_are_part_of_the_durable_policy(root: Path) -> None:
    assert _policy(root, denied_patterns=('secrets',), read_only_patterns=('vendor',)).durable_policy() == (
        ('secrets',),
        (),
        ('vendor',),
    )
    assert (
        _policy(root, denied_patterns=('secrets',)).durable_policy()
        != _policy(root, allowed_patterns=('secrets',)).durable_policy()
    )


@pytest.mark.parametrize('pattern', ['', '~/.ssh', '/secrets', '\\\\server\\share', 'C:/data', 'c:notes'])
@posix_only
def test_an_empty_absolute_or_home_relative_pattern_is_refused(root: Path, pattern: str) -> None:
    with pytest.raises(UserError, match='cannot be empty, absolute, or start with `~` or a drive such as `C:`'):
        _policy(root, denied_patterns=(pattern,))


async def test_windows_paths_are_matched_with_forward_slashes_and_any_case() -> None:
    workspace = PathPolicyWorkspace(
        Workspace(FakeWindowsBackend()),
        denied_patterns=('secrets',),
        allowed_patterns=('src/**', 'VENDOR/**'),
        read_only_patterns=('vendor',),
    )

    with pytest.raises(PermissionError, match=r"'SECRETS/key\.txt' is denied"):
        await workspace.stat('SECRETS\\key.txt')
    with pytest.raises(PermissionError, match=r"'D:/elsewhere/src/a\.txt' does not match any allowed pattern"):
        await workspace.stat('D:\\elsewhere\\src\\a.txt')
    with pytest.raises(PermissionError, match=r"'D:/src/a\.txt' does not match any allowed pattern"):
        await workspace.stat('D:\\src\\a.txt')
    with pytest.raises(WorkspaceReadOnlyError, match=r"'VENDOR/lib\.txt' is read-only"):
        await workspace.write_bytes('VENDOR\\lib.txt', b'x')
    assert (await workspace.stat('src\\notes.txt')).name == 'notes.txt'


async def test_windows_namespace_prefixes_are_checked_as_the_path_they_name() -> None:
    r"""`\\?\C:\project\secrets` is `C:\project\secrets`, and Windows `realpath` keeps the prefix it was given."""
    workspace = PathPolicyWorkspace(
        Workspace(FakeWindowsBackend()), denied_patterns=('secrets', '**/.env'), read_only_patterns=('vendor',)
    )

    with pytest.raises(PermissionError, match=r"'secrets/key\.pem' is denied"):
        await workspace.read_bytes('\\\\?\\C:\\project\\secrets\\key.pem')
    with pytest.raises(PermissionError, match=r"'secrets/key\.pem' is denied"):
        await workspace.read_bytes('//./C:/project/secrets/key.pem')
    with pytest.raises(WorkspaceReadOnlyError, match=r"'vendor/lib\.txt' is read-only"):
        await workspace.write_bytes('\\\\?\\C:\\project\\vendor\\lib.txt', b'x')
    with pytest.raises(PermissionError, match=r"'//server/share/\.env' is denied"):
        await workspace.read_bytes('\\\\?\\UNC\\server\\share\\.env')


class _OnDiskSpelling(FakeWindowsBackend):
    """`realpath` gives the on-disk spelling, as Windows does: `C:\\project\\CONFIG` is `C:\\project\\config`."""

    async def realpath(self, path: str) -> str:
        return ntpath.normpath(path).lower()

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        assert ntpath.normcase(path) == 'c:\\project\\config'
        return [FileEntry(name='secrets.yaml', path=ntpath.join(path, 'secrets.yaml'), is_dir=False, size=None)]


async def test_a_directory_spelled_in_another_case_is_still_walked() -> None:
    workspace = PathPolicyWorkspace(Workspace(_OnDiskSpelling()), denied_patterns=('config/secrets.yaml',))

    with pytest.raises(PermissionError, match=r"'CONFIG/secrets\.yaml' is denied"):
        await workspace.remove('CONFIG')
    with pytest.raises(PermissionError, match=r"'CONFIG/secrets\.yaml' is denied"):
        await workspace.copy('CONFIG', 'out')


@posix_only
async def test_the_working_directory_spelled_in_another_case_is_still_checked(root: Path) -> None:
    """On a case-insensitive filesystem, as macOS has by default, `REPO/secrets` is `repo/secrets`."""
    workspace = _policy(root, denied_patterns=('secrets',), read_only_patterns=('vendor',))
    other_case = root.parent / root.name.upper()

    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes(str(other_case / 'secrets' / 'key.pem'))
    with pytest.raises(PermissionError, match='denied by pattern'):
        await workspace.read_bytes(f'../{other_case.name}/secrets/key.pem')
    with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
        await workspace.write_bytes(str(other_case / 'vendor' / 'lib.py'), b'x')
    assert (root / 'vendor' / 'lib.py').read_text() == 'lib'
