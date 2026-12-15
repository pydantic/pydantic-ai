"""The opt-in `delete_file`, `move_file` and `copy_file` tools, and `create_parents`.

The tests that call `FileSystemToolset` methods with `workspace=` directly cover that public API outside a run,
which no recorded model request reaches; the rest drive the tools as a run calls them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import anyio
import anyio.to_thread
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import AbstractCapability, LocalWorkspace, on_event
from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.models.test import TestModel
from pydantic_ai.workspaces import FileEntry, LocalWorkspaceBackend
from pydantic_ai_harness.file_system import (
    DEFAULT_TOOL_NAMES,
    FILE_MANAGEMENT_TOOL_NAMES,
    FILE_SYSTEM_TOOL_NAMES,
    MAX_DIFF_SOURCE_CHARS,
    READ_ONLY_TOOL_NAMES,
    DirectoryCreatedEvent,
    FileChangeRequestedEvent,
    FileCopiedEvent,
    FileDeletedEvent,
    FileMovedEvent,
    FileOperation,
    FileSystem,
    FileSystemToolset,
)
from pydantic_ai_harness.file_system._toolset import MAX_PARENTS_TO_CREATE

from .._tool_calls import call_tool, call_tools


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _toolset(root: Path, *, create_parents: bool = False) -> FileSystemToolset[None]:
    return FileSystemToolset(
        root_dir=root,
        allowed_patterns=[],
        denied_patterns=['secret/*', 'secret.txt'],
        read_only_patterns=['locked/*', 'locked.txt'],
        max_read_lines=2000,
        max_list_results=1000,
        max_search_results=1000,
        max_find_results=1000,
        create_parents=create_parents,
    )


def _capability(root: Path, *, content_hashes: bool = True, create_parents: bool = False) -> FileSystem[None]:
    return FileSystem[None](
        root_dir=root,
        tools=[*DEFAULT_TOOL_NAMES, *FILE_MANAGEMENT_TOOL_NAMES],
        denied_patterns=['secret/*', 'secret.txt'],
        read_only_patterns=['locked/*', 'locked.txt'],
        content_hashes=content_hashes,
        create_parents=create_parents,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / 'a.txt').write_text('alpha\n')
    (tmp_path / 'b.txt').write_text('beta\n')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'locked.txt').write_text('locked\n')
    (tmp_path / 'secret.txt').write_text('secret\n')
    return tmp_path


@pytest.fixture
def ws(root: Path) -> LocalWorkspaceBackend:
    return LocalWorkspaceBackend(root)


@dataclass
class Recorder(AbstractCapability[None]):
    """Records the change requests and notifications, cancelling requests for the operations in `cancel`."""

    cancel: frozenset[FileOperation] = frozenset()
    requests: list[FileChangeRequestedEvent] = field(default_factory=list[FileChangeRequestedEvent])
    notifications: list[tuple[str, str, str | None]] = field(default_factory=list[tuple[str, str, str | None]])

    @on_event(FileChangeRequestedEvent)
    async def _on_request(self, ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        self.requests.append(event)
        if event.operation in self.cancel:
            event.cancel('not today')

    @on_event(FileDeletedEvent, FileMovedEvent, FileCopiedEvent, DirectoryCreatedEvent)
    async def _on_done(
        self,
        ctx: RunContext[None],
        event: FileDeletedEvent | FileMovedEvent | FileCopiedEvent | DirectoryCreatedEvent,
    ) -> None:
        source = event.source if isinstance(event, FileMovedEvent | FileCopiedEvent) else None
        self.notifications.append((type(event).__name__, event.path, source))


@dataclass
class Meddler(AbstractCapability[None]):
    """Runs `change` while the change to `path` is announced, as another writer could during a slow approval."""

    path: str
    change: Callable[[], object]

    @on_event(FileChangeRequestedEvent)
    async def _on_request(self, ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        if event.path == self.path:
            await anyio.to_thread.run_sync(self.change)


class Unreadable(LocalWorkspaceBackend):
    """Refuses to read a file whose name starts with `unreadable`, as a workspace can for a file it may not open."""

    async def read_bytes(self, path: str) -> bytes:
        if Path(path).name.startswith('unreadable'):
            raise PermissionError(path)
        return await super().read_bytes(path)


def _requests(recorder: Recorder) -> list[tuple[str, str, str | None, str]]:
    return [(event.operation, event.path, event.source, event.diff) for event in recorder.requests]


async def _run(
    root: Path, calls: Sequence[tuple[str, dict[str, object]]], recorder: Recorder, **options: bool
) -> list[str]:
    return await call_tools([_capability(root, **options), recorder], calls, workspace=LocalWorkspaceBackend(root))


class TestToolSelection:
    def test_the_default_tools_stay_the_same(self) -> None:
        assert not set(FILE_MANAGEMENT_TOOL_NAMES) & set(DEFAULT_TOOL_NAMES)
        assert not set(FILE_MANAGEMENT_TOOL_NAMES) & READ_ONLY_TOOL_NAMES
        # Selecting every other tool, as an application could before these existed, adds none that deletes.
        assert not set(FILE_MANAGEMENT_TOOL_NAMES) & set(FILE_SYSTEM_TOOL_NAMES)

    async def test_named_tools_are_offered_except_on_a_read_only_workspace(self, root: Path) -> None:
        for capabilities, offered in [
            ([FileSystem[None](root_dir=root), LocalWorkspace[None](root)], False),
            ([FileSystem[None](root_dir=root, tools=FILE_SYSTEM_TOOL_NAMES), LocalWorkspace[None](root)], False),
            ([_capability(root), LocalWorkspace[None](root)], True),
            ([_capability(root), LocalWorkspace[None](root, read_only=True)], False),
        ]:
            model = TestModel(call_tools=[])
            await Agent(model, deps_type=type(None), capabilities=capabilities).run('Inspect tools')
            assert model.last_model_request_parameters is not None
            names = {tool.name for tool in model.last_model_request_parameters.function_tools}
            assert (set(FILE_MANAGEMENT_TOOL_NAMES) <= names) is offered
            assert not (set(FILE_MANAGEMENT_TOOL_NAMES) & names) or offered


class TestDeleteFile:
    async def test_deletes_a_file(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        assert await _toolset(root).delete_file('a.txt', workspace=ws) == 'Deleted a.txt.'
        assert not (root / 'a.txt').exists()

    async def test_expected_hash_guards_the_delete(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        toolset = _toolset(root)
        with pytest.raises(ModelRetry, match='Conflict'):
            await toolset.delete_file('a.txt', expected_hash='stale', workspace=ws)
        assert (root / 'a.txt').exists()
        await toolset.delete_file('a.txt', expected_hash=_hash('alpha\n'), workspace=ws)
        assert not (root / 'a.txt').exists()

    @pytest.mark.parametrize(
        ('path', 'message'),
        [
            ('missing.txt', 'File not found: missing.txt'),
            ('dir', 'is a directory; delete_file only works on files'),
            ('locked.txt', 'protected'),
            ('secret.txt', 'denied'),
        ],
    )
    async def test_refuses(self, root: Path, ws: LocalWorkspaceBackend, path: str, message: str) -> None:
        with pytest.raises(ModelRetry, match=message):
            await _toolset(root).delete_file(path, workspace=ws)
        assert {p.name for p in root.iterdir()} == {'a.txt', 'b.txt', 'dir', 'locked.txt', 'secret.txt'}

    async def test_announces_and_reports_the_delete(self, root: Path) -> None:
        recorder = Recorder()
        results = await _run(
            root,
            [('delete_file', {'path': 'a.txt', 'expected_hash': _hash('alpha\n')}), ('delete_file', {'path': 'b.txt'})],
            recorder,
        )
        assert results == ['Deleted a.txt.', 'Deleted b.txt.']
        assert _requests(recorder) == [
            ('delete', 'a.txt', None, '--- a/a.txt\n+++ b/a.txt\n@@ -1 +0,0 @@\n-alpha'),
            ('delete', 'b.txt', None, '--- a/b.txt\n+++ b/b.txt\n@@ -1 +0,0 @@\n-beta'),
        ]
        assert recorder.notifications == [('FileDeletedEvent', 'a.txt', None), ('FileDeletedEvent', 'b.txt', None)]

    async def test_a_cancelled_delete_keeps_the_file(self, root: Path) -> None:
        recorder = Recorder(cancel=frozenset({'delete'}))
        assert await _run(root, [('delete_file', {'path': 'a.txt'})], recorder, content_hashes=False) == [
            "['a.txt' was not deleted: not today]"
        ]
        assert (root / 'a.txt').read_text() == 'alpha\n'
        assert recorder.notifications == []

    async def test_a_file_changed_during_approval_is_not_deleted(self, root: Path) -> None:
        """`expected_hash` is checked again once the listener returns, so an approved delete keeps newer content."""
        results = await call_tools(
            [_capability(root), Meddler('a.txt', lambda: (root / 'a.txt').write_text('edited\n'))],
            [('delete_file', {'path': 'a.txt', 'expected_hash': _hash('alpha\n')})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert 'Conflict' in results[0]
        assert (root / 'a.txt').read_text() == 'edited\n'

    async def test_a_directory_swapped_in_during_approval_is_not_removed(self, root: Path) -> None:
        """An unreadable file has no hash to guard its delete, so only the file check keeps the directory."""
        unreadable = root / 'unreadable.txt'
        unreadable.write_text('u')

        def swap() -> None:
            unreadable.unlink()
            unreadable.mkdir()
            (unreadable / 'kept.txt').write_text('kept')

        results = await call_tools(
            [_capability(root), Meddler('unreadable.txt', swap)],
            [('delete_file', {'path': 'unreadable.txt'})],
            workspace=Unreadable(root),
        )

        assert 'is a directory; delete_file only works on files' in results[0]
        assert (unreadable / 'kept.txt').read_text() == 'kept'

    async def test_a_file_retargeted_during_approval_is_not_deleted(self, root: Path) -> None:
        """The same bytes behind another symlink target pass the hash check, so the real path is checked too."""
        for directory in ('public', 'other'):
            (root / directory).mkdir()
            (root / directory / 'b.txt').write_text('same\n')
        (root / 'link').symlink_to('public')

        def retarget() -> None:
            (root / 'link').unlink()
            (root / 'link').symlink_to('other')

        results = await call_tools(
            [_capability(root), Meddler('link/b.txt', retarget)],
            [('delete_file', {'path': 'link/b.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert "Path 'link/b.txt' was replaced while the change was announced" in results[0]
        assert (root / 'other' / 'b.txt').read_text() == 'same\n'
        assert (root / 'public' / 'b.txt').read_text() == 'same\n'


class TestMoveFile:
    async def test_moves_and_replaces_a_file(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        toolset = _toolset(root)
        assert await toolset.move_file('a.txt', 'dir/a.txt', workspace=ws) == 'Moved a.txt to dir/a.txt.'
        await toolset.move_file('dir/a.txt', 'b.txt', expected_hash=_hash('alpha\n'), workspace=ws)
        assert not (root / 'a.txt').exists()
        assert not (root / 'dir' / 'a.txt').exists()
        assert (root / 'b.txt').read_text() == 'alpha\n'

    @pytest.mark.parametrize(
        ('source', 'destination', 'message'),
        [
            ('missing.txt', 'x.txt', 'File not found: missing.txt'),
            ('dir', 'x', 'is a directory; move_file only works on files'),
            ('locked.txt', 'x.txt', 'protected'),
            ('secret.txt', 'x.txt', 'denied'),
            ('a.txt', 'locked/a.txt', 'protected'),
            ('a.txt', 'secret/a.txt', 'denied'),
            ('a.txt', 'a.txt', 'is the file being moved or copied'),
            ('public/a.txt', 'link/a.txt', 'is the file being moved or copied'),
            ('a.txt', 'dir', "Path 'dir' exists and is not a regular file"),
            ('a.txt', 'new/a.txt', "Parent directory 'new' does not exist"),
            ('a.txt', 'b.txt/a.txt', 'has a parent that is not a directory'),
        ],
    )
    async def test_refuses(
        self, root: Path, ws: LocalWorkspaceBackend, source: str, destination: str, message: str
    ) -> None:
        (root / 'public').mkdir()
        (root / 'public' / 'a.txt').write_text('public\n')
        (root / 'link').symlink_to('public')
        with pytest.raises(ModelRetry, match=message):
            await _toolset(root).move_file(source, destination, workspace=ws)
        assert (root / 'a.txt').read_text() == 'alpha\n'
        assert (root / 'public' / 'a.txt').read_text() == 'public\n'

    async def test_a_stale_hash_refuses_the_move(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        with pytest.raises(ModelRetry, match='Conflict'):
            await _toolset(root).move_file('a.txt', 'c.txt', expected_hash='stale', workspace=ws)
        assert not (root / 'c.txt').exists()

    async def test_announces_and_reports_the_move(self, root: Path) -> None:
        recorder = Recorder()
        results = await _run(
            root,
            [
                ('move_file', {'source': 'a.txt', 'destination': 'c.txt', 'expected_hash': _hash('alpha\n')}),
                ('move_file', {'source': 'b.txt', 'destination': 'dir/b.txt'}),
            ],
            recorder,
        )
        assert results == ['Moved a.txt to c.txt.', 'Moved b.txt to dir/b.txt.']
        # Each is announced as the write it makes at its destination, with the file it comes from as `source`.
        assert _requests(recorder) == [
            ('move', 'c.txt', 'a.txt', '--- a/c.txt\n+++ b/c.txt\n@@ -0,0 +1 @@\n+alpha'),
            ('move', 'dir/b.txt', 'b.txt', '--- a/dir/b.txt\n+++ b/dir/b.txt\n@@ -0,0 +1 @@\n+beta'),
        ]
        assert recorder.notifications == [
            ('FileMovedEvent', 'c.txt', 'a.txt'),
            ('FileMovedEvent', 'dir/b.txt', 'b.txt'),
        ]

    async def test_a_cancelled_move_keeps_the_file(self, root: Path) -> None:
        recorder = Recorder(cancel=frozenset({'move'}))
        assert await _run(
            root, [('move_file', {'source': 'a.txt', 'destination': 'c.txt'})], recorder, content_hashes=False
        ) == ["['c.txt' was not moved: not today]"]
        assert (root / 'a.txt').exists()
        assert not (root / 'c.txt').exists()


class TestCopyFile:
    async def test_copies_and_replaces_a_file(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        toolset = _toolset(root)
        assert await toolset.copy_file('a.txt', 'dir/a.txt', workspace=ws) == 'Copied a.txt to dir/a.txt.'
        await toolset.copy_file('a.txt', 'b.txt', workspace=ws)
        assert [(root / name).read_text() for name in ('a.txt', 'b.txt', 'dir/a.txt')] == ['alpha\n'] * 3

    async def test_a_read_only_source_can_be_copied(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        await _toolset(root).copy_file('locked.txt', 'unlocked.txt', workspace=ws)
        assert (root / 'unlocked.txt').read_text() == 'locked\n'

    @pytest.mark.parametrize(
        ('source', 'destination', 'message'),
        [
            ('missing.txt', 'x.txt', 'File not found: missing.txt'),
            ('dir', 'x', 'is a directory; copy_file only works on files'),
            ('secret.txt', 'x.txt', 'denied'),
            ('a.txt', 'locked.txt', 'protected'),
            ('a.txt', 'secret/a.txt', 'denied'),
            ('a.txt', 'a.txt', 'is the file being moved or copied'),
            ('public/a.txt', 'link/a.txt', 'is the file being moved or copied'),
        ],
    )
    async def test_refuses(
        self, root: Path, ws: LocalWorkspaceBackend, source: str, destination: str, message: str
    ) -> None:
        (root / 'public').mkdir()
        (root / 'public' / 'a.txt').write_text('public\n')
        (root / 'link').symlink_to('public')
        with pytest.raises(ModelRetry, match=message):
            await _toolset(root).copy_file(source, destination, workspace=ws)
        assert (root / 'public' / 'a.txt').read_text() == 'public\n'
        assert (root / 'locked.txt').read_text() == 'locked\n'
        assert not (root / 'x.txt').exists()

    async def test_announces_reports_and_can_be_cancelled(self, root: Path) -> None:
        recorder = Recorder()
        assert await _run(root, [('copy_file', {'source': 'a.txt', 'destination': 'c.txt'})], recorder) == [
            'Copied a.txt to c.txt.'
        ]
        assert _requests(recorder) == [('copy', 'c.txt', 'a.txt', '--- a/c.txt\n+++ b/c.txt\n@@ -0,0 +1 @@\n+alpha')]
        assert recorder.notifications == [('FileCopiedEvent', 'c.txt', 'a.txt')]

        cancelling = Recorder(cancel=frozenset({'copy'}))
        assert await _run(root, [('copy_file', {'source': 'a.txt', 'destination': 'd.txt'})], cancelling) == [
            "['d.txt' was not copied: not today]"
        ]
        assert not (root / 'd.txt').exists()

    async def test_replacing_a_file_diffs_from_it_and_a_binary_source_has_headers_only(self, root: Path) -> None:
        (root / 'blob.bin').write_bytes(b'\x00\x01')
        (root / 'big.txt').write_text('x' * (4 * MAX_DIFF_SOURCE_CHARS + 1))
        recorder = Recorder()
        await _run(
            root,
            [
                ('copy_file', {'source': 'a.txt', 'destination': 'b.txt'}),
                ('copy_file', {'source': 'blob.bin', 'destination': 'blob2.bin'}),
                ('copy_file', {'source': 'big.txt', 'destination': 'big2.txt'}),
            ],
            recorder,
        )
        assert _requests(recorder) == [
            ('copy', 'b.txt', 'a.txt', '--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-beta\n+alpha'),
            ('copy', 'blob2.bin', 'blob.bin', '--- a/blob2.bin\n+++ b/blob2.bin'),
            ('copy', 'big2.txt', 'big.txt', '--- a/big2.txt\n+++ b/big2.txt'),
        ]
        assert [event.truncated for event in recorder.requests] == [False, True, True]


@dataclass
class Relinker(AbstractCapability[None]):
    """Changes the workspace while a change is announced, as another writer could during a slow approval."""

    root: Path
    target: str

    @on_event(FileChangeRequestedEvent)
    async def _on_request(self, ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
        link = self.root / 'link'
        await anyio.Path(link).unlink()
        await anyio.Path(link).symlink_to(self.target)


class TestTransferGuardedAfterApproval:
    @pytest.mark.parametrize(
        ('name', 'destination', 'meddled', 'content'),
        [
            ('copy_file', 'b.txt', 'b.txt', 'changed\n'),
            ('copy_file', 'c.txt', 'c.txt', 'appeared\n'),
            ('move_file', 'c.txt', 'a.txt', 'edited\n'),
        ],
    )
    async def test_a_source_or_destination_changed_during_approval_is_a_conflict(
        self, root: Path, name: str, destination: str, meddled: str, content: str
    ) -> None:
        before = {path.name: path.read_text() for path in root.iterdir() if path.is_file()}

        results = await call_tools(
            [_capability(root), Meddler(destination, lambda: (root / meddled).write_text(content))],
            [(name, {'source': 'a.txt', 'destination': destination})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert 'Conflict' in results[0]
        assert {path.name: path.read_text() for path in root.iterdir() if path.is_file()} == {
            **before,
            meddled: content,
        }

    @pytest.mark.parametrize('name', ['move_file', 'copy_file'])
    async def test_a_destination_retargeted_during_approval_is_refused(self, root: Path, name: str) -> None:
        """The same bytes behind another symlink target pass the hash check, so the real path is checked too."""
        for directory in ('public', 'other'):
            (root / directory).mkdir()
            (root / directory / 'b.txt').write_text('same\n')
        (root / 'link').symlink_to('public')

        def retarget() -> None:
            (root / 'link').unlink()
            (root / 'link').symlink_to('other')

        results = await call_tools(
            [_capability(root), Meddler('link/b.txt', retarget)],
            [(name, {'source': 'a.txt', 'destination': 'link/b.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert "Path 'link/b.txt' was replaced while the change was announced" in results[0]
        assert (root / 'other' / 'b.txt').read_text() == 'same\n'
        assert (root / 'public' / 'b.txt').read_text() == 'same\n'
        assert (root / 'a.txt').read_text() == 'alpha\n'

    @pytest.mark.parametrize('create_parents', [False, True])
    @pytest.mark.parametrize('name', ['move_file', 'copy_file'])
    async def test_a_parent_removed_during_approval_is_checked_again(
        self, root: Path, name: str, create_parents: bool
    ) -> None:
        """The workspace would recreate it unannounced, even without `create_parents`."""
        (root / 'out').mkdir()
        recorder = Recorder()

        results = await call_tools(
            [
                _capability(root, create_parents=create_parents),
                Meddler('out/c.txt', (root / 'out').rmdir),
                recorder,
            ],
            [(name, {'source': 'a.txt', 'destination': 'out/c.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        operations = [(event.operation, event.path) for event in recorder.requests]
        if create_parents:
            assert operations == [(name.removesuffix('_file'), 'out/c.txt'), ('create_directory', 'out')]
            assert (root / 'out' / 'c.txt').read_text() == 'alpha\n'
        else:
            assert "Parent directory 'out' does not exist" in results[0]
            assert operations == [(name.removesuffix('_file'), 'out/c.txt')]
            assert not (root / 'out').exists()
            assert (root / 'a.txt').read_text() == 'alpha\n'

    async def test_an_unreadable_destination_is_replaced_unguarded(self, root: Path) -> None:
        """As `write_file` replaces a file it can't read: there is no hash to guard it with."""
        (root / 'unreadable.txt').write_text('old\n')
        results = await call_tools(
            [_capability(root)],
            [('copy_file', {'source': 'a.txt', 'destination': 'unreadable.txt'})],
            workspace=Unreadable(root),
        )
        assert results[0] == 'Copied a.txt to unreadable.txt.'
        assert (root / 'unreadable.txt').read_text() == 'alpha\n'

    async def test_an_unreadable_source_is_moved_and_announced_as_headers(self, root: Path) -> None:
        """The workspace can move a file it can't read; the source is only read for a listener's diff."""
        (root / 'unreadable.txt').write_text('private\n')
        recorder = Recorder()
        results = await call_tools(
            [_capability(root), recorder],
            [('move_file', {'source': 'unreadable.txt', 'destination': 'c.txt'})],
            workspace=Unreadable(root),
        )
        assert results[0] == 'Moved unreadable.txt to c.txt.'
        assert (root / 'c.txt').read_text() == 'private\n'
        assert _requests(recorder) == [('move', 'c.txt', 'unreadable.txt', '--- a/c.txt\n+++ b/c.txt')]
        assert [event.truncated for event in recorder.requests] == [True]

        # A copy has to read it, so it still fails, before anything is announced.
        (root / 'unreadable2.txt').write_text('private\n')
        results = await call_tools(
            [_capability(root), recorder],
            [('copy_file', {'source': 'unreadable2.txt', 'destination': 'd.txt'})],
            workspace=Unreadable(root),
        )
        assert 'unreadable2.txt' in results[0]
        assert len(recorder.requests) == 1
        assert not (root / 'd.txt').exists()


class TestSymlinkSource:
    @pytest.mark.parametrize('name', ['move_file', 'copy_file'])
    async def test_a_symlink_source_is_refused(self, root: Path, ws: LocalWorkspaceBackend, name: str) -> None:
        """Moved or copied as a link, `sub/link -> ../a.txt` would lead outside the root from `link`."""
        (root / 'sub').mkdir()
        (root / 'sub' / 'link').symlink_to('../a.txt')
        toolset = _toolset(root)
        transfer = toolset.move_file if name == 'move_file' else toolset.copy_file

        with pytest.raises(ModelRetry, match=f"Path 'sub/link' is a symlink; {name} only works on regular files"):
            await transfer('sub/link', 'link', workspace=ws)

        assert (root / 'sub' / 'link').is_symlink()
        assert not (root / 'link').is_symlink()


class TestSourceRecheckedAfterApproval:
    @pytest.mark.parametrize(
        ('name', 'target', 'message'),
        [
            ('copy_file', 'secret', 'denied'),
            ('move_file', 'locked', 'protected'),
            ('copy_file', 'other', 'was replaced while the change was announced'),
        ],
    )
    async def test_a_source_changed_during_approval_is_refused(
        self, root: Path, name: str, target: str, message: str
    ) -> None:
        for directory in ('public', 'secret', 'locked', 'other'):
            (root / directory).mkdir()
            (root / directory / 'item.txt').write_text(directory)
        (root / 'link').symlink_to('public')

        results = await call_tools(
            [_capability(root), Relinker(root, target)],
            [(name, {'source': 'link/item.txt', 'destination': 'result.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert message in results[0]
        assert not (root / 'result.txt').exists()
        assert (root / target / 'item.txt').exists()

    async def test_a_source_replaced_by_a_directory_during_approval_is_refused(self, root: Path) -> None:
        @dataclass
        class Replacer(AbstractCapability[None]):
            @on_event(FileChangeRequestedEvent)
            async def _on_request(self, ctx: RunContext[None], event: FileChangeRequestedEvent) -> None:
                await anyio.Path(root / 'a.txt').unlink()
                await anyio.Path(root / 'a.txt').mkdir()

        results = await call_tools(
            [_capability(root), Replacer()],
            [('move_file', {'source': 'a.txt', 'destination': 'c.txt', 'expected_hash': _hash('alpha\n')})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert 'is a directory; move_file only works on files' in results[0]
        assert not (root / 'c.txt').exists()


class TestCreateParents:
    async def test_write_move_and_copy_create_missing_parents(self, root: Path, ws: LocalWorkspaceBackend) -> None:
        toolset = _toolset(root, create_parents=True)
        assert 'Wrote' in await toolset.write_file('out/charts/sales.csv', 'week,sales\n', workspace=ws)
        await toolset.copy_file('a.txt', 'copies/deep/a.txt', workspace=ws)
        await toolset.move_file('b.txt', 'moved/b.txt', workspace=ws)
        assert (root / 'out' / 'charts' / 'sales.csv').read_text() == 'week,sales\n'
        assert (root / 'copies' / 'deep' / 'a.txt').read_text() == 'alpha\n'
        assert (root / 'moved' / 'b.txt').read_text() == 'beta\n'

    async def test_a_missing_filesystem_root_ends_the_parent_walk(self, root: Path) -> None:
        class Vanished(LocalWorkspaceBackend):
            """Finds nothing at any path, up to the filesystem root, as when a drive goes away."""

            async def stat(self, path: str) -> FileEntry:
                raise FileNotFoundError(path)

        with pytest.raises(ModelRetry, match='No parent directory of the path exists'):
            await _toolset(root, create_parents=True).write_file('out/new.txt', 'x\n', workspace=Vanished(root))
        assert not (root / 'out').exists()

    async def test_a_deeply_nested_path_stops_the_parent_walk(self, root: Path) -> None:
        stats: list[str] = []

        class Counting(LocalWorkspaceBackend):
            async def stat(self, path: str) -> FileEntry:
                stats.append(path)
                return await super().stat(path)

        deep = '/'.join(['d'] * 500) + '/new.txt'
        with pytest.raises(ModelRetry, match=f'more than {MAX_PARENTS_TO_CREATE} missing parent directories'):
            await _toolset(root, create_parents=True).write_file(deep, 'x\n', workspace=Counting(root))
        assert len(stats) <= MAX_PARENTS_TO_CREATE + 2
        assert not (root / 'd').exists()

        # Without `create_parents` the walk is bounded the same way, and the missing parent is refused.
        stats.clear()
        with pytest.raises(ModelRetry, match='does not exist'):
            await _toolset(root).write_file(deep, 'x\n', workspace=Counting(root))
        assert len(stats) <= MAX_PARENTS_TO_CREATE + 2

    @pytest.mark.parametrize(
        ('path', 'message', 'created'),
        [
            ('secret/new/file.txt', 'denied', 'secret'),
            ('locked/new/file.txt', 'protected', 'locked'),
            ('a.txt/new/file.txt', 'has a parent that is not a directory', 'a.txt/new'),
        ],
    )
    async def test_refused_parents_are_not_created(
        self, root: Path, ws: LocalWorkspaceBackend, path: str, message: str, created: str
    ) -> None:
        with pytest.raises(ModelRetry, match=message):
            await _toolset(root, create_parents=True).write_file(path, 'content\n', workspace=ws)
        assert not (root / created).is_dir()

    async def test_each_parent_is_announced_before_the_write(self, root: Path) -> None:
        recorder = Recorder()
        results = await _run(
            root, [('write_file', {'path': 'out/charts/sales.csv', 'content': 'x\n'})], recorder, create_parents=True
        )
        content_hash = _hash('x\n')
        assert results == [f'Wrote 2 chars (1 lines) to out/charts/sales.csv. [hash:{content_hash}]']
        assert [(operation, path) for operation, path, _, _ in _requests(recorder)] == [
            ('create_directory', 'out'),
            ('create_directory', 'out/charts'),
            ('write', 'out/charts/sales.csv'),
        ]
        assert recorder.notifications == [
            ('DirectoryCreatedEvent', 'out', None),
            ('DirectoryCreatedEvent', 'out/charts', None),
        ]

    @pytest.mark.parametrize(
        ('name', 'arguments'),
        [
            ('write_file', {'path': 'out/file.txt', 'content': 'x'}),
            ('move_file', {'source': 'a.txt', 'destination': 'out/a.txt'}),
            ('copy_file', {'source': 'a.txt', 'destination': 'out/a.txt'}),
        ],
    )
    async def test_a_cancelled_parent_stops_the_change(
        self, root: Path, name: str, arguments: dict[str, object]
    ) -> None:
        recorder = Recorder(cancel=frozenset({'create_directory'}))
        assert await _run(root, [(name, arguments)], recorder, create_parents=True) == [
            "['out' was not created: not today]"
        ]
        # Refused at the parent: the file's own write, move or copy is never announced.
        assert [event.operation for event in recorder.requests] == ['create_directory']
        assert not (root / 'out').exists()
        assert (root / 'a.txt').exists()

    async def test_a_parent_that_appeared_during_its_announcement_is_used(self, root: Path) -> None:
        recorder = Recorder()
        results = await call_tools(
            [_capability(root, create_parents=True), recorder, Meddler('out', (root / 'out').mkdir)],
            [('write_file', {'path': 'out/charts/sales.csv', 'content': 'x\n'})],
            workspace=LocalWorkspaceBackend(root),
        )
        assert results[0].startswith('Wrote 2 chars')
        # `out` was not created by this call, so only `out/charts` is reported.
        assert recorder.notifications == [('DirectoryCreatedEvent', 'out/charts', None)]

    @pytest.mark.parametrize('announced', ['out', 'out/charts'])
    async def test_a_file_in_the_way_of_a_parent_during_its_announcement_is_refused(
        self, root: Path, announced: str
    ) -> None:
        def block() -> None:
            if (root / 'out').is_dir():
                (root / 'out').rmdir()
            (root / 'out').write_text('in the way')

        results = await call_tools(
            [_capability(root, create_parents=True), Meddler(announced, block)],
            [('write_file', {'path': 'out/charts/sales.csv', 'content': 'x\n'})],
            workspace=LocalWorkspaceBackend(root),
        )
        assert "Path 'out/charts/sales.csv' has a parent that is not a directory." in results[0]
        assert (root / 'out').read_text() == 'in the way'

    async def test_a_source_edited_during_a_parents_announcement_fails_its_expected_hash(self, root: Path) -> None:
        """The source is read for the move's diff after the parents are announced, so that read can't vouch for it."""
        results = await call_tools(
            [_capability(root, create_parents=True), Meddler('out', lambda: (root / 'a.txt').write_text('edited\n'))],
            [('move_file', {'source': 'a.txt', 'destination': 'out/a.txt', 'expected_hash': _hash('alpha\n')})],
            workspace=LocalWorkspaceBackend(root),
        )
        assert 'Conflict' in results[0]
        assert (root / 'a.txt').read_text() == 'edited\n'
        assert not (root / 'out' / 'a.txt').exists()

    @pytest.mark.parametrize('name', ['move_file', 'copy_file'])
    async def test_a_source_retargeted_during_a_parents_announcement_is_never_read(self, root: Path, name: str) -> None:
        """The source is checked again before it is read for the diff, so a listener never sees a denied file."""
        for directory in ('public', 'secret'):
            (root / directory).mkdir()
            (root / directory / 'item.txt').write_text(f'{directory}\n')
        (root / 'link').symlink_to('public')
        recorder = Recorder()

        def retarget() -> None:
            (root / 'link').unlink()
            (root / 'link').symlink_to('secret')

        results = await call_tools(
            [_capability(root, create_parents=True), recorder, Meddler('out', retarget)],
            [(name, {'source': 'link/item.txt', 'destination': 'out/item.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert 'denied' in results[0]
        assert [event.operation for event in recorder.requests] == ['create_directory']
        assert not (root / 'out' / 'item.txt').exists()
        assert (root / 'secret' / 'item.txt').read_text() == 'secret\n'

    async def test_a_destination_retargeted_during_a_parents_announcement_is_refused(self, root: Path) -> None:
        for directory in ('public', 'other'):
            (root / directory).mkdir()
        (root / 'link').symlink_to('public')
        recorder = Recorder()

        def retarget() -> None:
            (root / 'link').unlink()
            (root / 'link').symlink_to('other')

        results = await call_tools(
            [_capability(root, create_parents=True), recorder, Meddler('link/out', retarget)],
            [('copy_file', {'source': 'a.txt', 'destination': 'link/out/a.txt'})],
            workspace=LocalWorkspaceBackend(root),
        )

        assert "Path 'link/out/a.txt' was replaced while the change was announced" in results[0]
        assert [event.operation for event in recorder.requests] == ['create_directory']
        assert not (root / 'public' / 'out' / 'a.txt').exists()
        assert not (root / 'other' / 'out' / 'a.txt').exists()

    async def test_off_by_default(self, root: Path) -> None:
        result = await call_tool(
            [FileSystem[None](root_dir=root)],
            'write_file',
            {'path': 'out/file.txt', 'content': 'x'},
            workspace=LocalWorkspaceBackend(root),
        )
        assert "Parent directory 'out' does not exist" in result
