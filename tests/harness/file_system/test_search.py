"""Search on command-capable workspaces without ripgrep."""

import logging
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

import pytest

from pydantic_ai.exceptions import ModelRetry
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceCommand,
)
from pydantic_ai_harness.file_system import FileSystem, FileSystemToolset

from .conftest import tools_path

ONE = '[1 matching line in 1 file]\n'
"""The count header of a search that found one matching line."""


class CountingBackend(LocalWorkspaceBackend):
    def __init__(self, root: Path, path: str) -> None:
        super().__init__(root, env={'PATH': path})
        self.commands = 0
        self.reads = 0
        self.realpaths = 0

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.commands += 1
        return await super().run(command, shell=shell, env=env, timeout=timeout)

    async def realpath(self, path: str) -> str:
        self.realpaths += 1
        return await super().realpath(path)

    # Never called: the tests assert `reads == 0`, searching reads no file one by one.
    async def read_bytes(self, path: str) -> bytes:  # pragma: no cover
        self.reads += 1
        return await super().read_bytes(path)


async def test_no_rg_uses_one_command_and_preserves_ignores(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'visible.py').write_text('needle\n')
    (tmp_path / 'ignored').mkdir()
    (tmp_path / 'ignored' / 'secret.py').write_text('needle\n')
    (tmp_path / '.gitignore').write_text('ignored/\n')
    (tmp_path / '.hidden.py').write_text('needle\n')
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    backend = CountingBackend(tmp_path, no_rg_path)
    workspace = Workspace(backend)
    tools = FileSystem[None](tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', workspace=workspace) == '[1 matching line in 1 file]\nsrc/visible.py:1:needle'
    assert backend.commands == 2  # probe then POSIX search with canonical paths
    assert backend.reads == 0
    assert await tools.list_files(glob='*.py', workspace=workspace) == 'src/visible.py'
    assert backend.commands == 3
    assert backend.reads == 0


async def test_no_rg_search_files_is_one_command_and_confines_symlinks(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'safe.txt').write_text('needle\n')
    (tmp_path / 'secret.txt').write_text('needle\n')
    (tmp_path / 'alias.txt').symlink_to('secret.txt')
    outside = tmp_path.parent / f'{tmp_path.name}-outside'
    outside.write_text('needle\n')
    try:
        (tmp_path / 'escape.txt').symlink_to(outside)
        backend = CountingBackend(tmp_path, no_rg_path)
        tools = FileSystem[None](root_dir=tmp_path, denied_patterns=['secret.txt']).get_toolset()
        assert isinstance(tools, FileSystemToolset)
        workspace = Workspace(backend)
        await tools.grep('absent', workspace=workspace)  # Discover the missing sandbox rg.
        backend.commands = 0
        result = await tools.search_files('needle', workspace=workspace)
        assert 'safe.txt:1:needle' in result
        assert 'secret.txt' not in result
        assert 'alias.txt' not in result
        assert 'escape.txt' not in result
        assert backend.commands <= 2
        assert backend.reads == 0
    finally:
        outside.unlink()


async def test_many_search_results_use_batched_path_checks(tmp_path: Path, no_rg_path: str) -> None:
    for index in range(20):
        (tmp_path / f'{index:02}.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, max_search_results=25, max_find_results=25).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    await tools.search_files('absent', workspace=backend)
    # A search's output starts with its count header; a listing has none.
    for call, lines in (
        (lambda: tools.search_files('needle', workspace=backend), 21),
        (lambda: tools.grep('needle', workspace=backend), 21),
        (lambda: tools.list_files(workspace=backend), 20),
    ):
        backend.commands = 0
        backend.realpaths = 0
        assert len((await call()).splitlines()) == lines
        assert backend.commands <= 3
        # The root, the working directory and the search start; the results are checked in the search command.
        assert backend.realpaths <= 3


async def test_large_listing_checks_paths_in_search_command(tmp_path: Path, no_rg_path: str) -> None:
    for index in range(600):
        (tmp_path / f'{index:03}.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, max_find_results=600).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert len((await tools.list_files(workspace=backend)).splitlines()) == 600
    assert backend.commands <= 3
    assert backend.reads == 0


async def test_first_search_files_uses_command_not_walker(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'visible.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.search_files('needle', workspace=backend) == '[1 matching line in 1 file]\nvisible.txt:1:needle'
    assert backend.commands == 2  # probe rg, then search with canonical paths
    assert backend.reads == 0


async def test_no_rg_ignore_and_failure_are_not_silent(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'visible.txt').write_text('needle\n')
    (tmp_path / 'hidden.txt').write_text('needle\n')
    (tmp_path / '.ignore').write_text('hidden.txt\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = Workspace(backend)
    await tools.grep('absent', workspace=workspace)
    assert 'hidden.txt' not in await tools.search_files('needle', workspace=workspace)
    assert backend.reads == 0


async def test_explicit_hidden_file_glob_and_omission_count(tmp_path: Path) -> None:
    (tmp_path / '.hidden.py').write_text('needle\n')
    (tmp_path / '.another.py').write_text('needle\n')
    (tmp_path / 'visible.py').write_text('needle\n')
    backend = LocalWorkspaceBackend(tmp_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    listing = await tools.list_directory(workspace=backend)
    assert '2 hidden' in listing
    assert '.hidden.py' in await tools.find_files('.hidden.py', workspace=backend)
    assert '.hidden.py' in await tools.search_files('needle', include_glob='.hidden.py', workspace=backend)
    assert '.hidden.py' in await tools.list_files(glob='.hidden.py', workspace=backend)


async def test_recursive_find_reports_hidden_omissions(tmp_path: Path) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / '.secret.txt').write_text('needle\n')
    (tmp_path / 'src' / 'visible.txt').write_text('needle\n')
    (tmp_path / '.private').mkdir()
    (tmp_path / '.private' / 'secret.txt').write_text('needle\n')
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    result = await tools.find_files('**/*.txt', workspace=LocalWorkspaceBackend(tmp_path))
    assert '2 hidden entries omitted' in result
    assert 'src/visible.txt' in result


async def test_nested_gitignore_on_posix_search(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / '.gitignore').write_text('ignored.txt\n')
    (tmp_path / 'src' / 'ignored.txt').write_text('needle\n')
    (tmp_path / 'src' / 'visible.txt').write_text('needle\n')
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert (
        await tools.search_files('needle', workspace=backend) == '[1 matching line in 1 file]\nsrc/visible.txt:1:needle'
    )
    assert backend.reads == 0


async def test_posix_grep_explicit_ignored_file(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / '.gitignore').write_text('ignored.txt\n')
    (tmp_path / 'ignored.txt').write_text('needle\n')
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', workspace=backend) == 'No matches found.'
    assert await tools.grep('needle', path='ignored.txt', workspace=backend) == (
        '[1 matching line in 1 file]\nignored.txt:1:needle'
    )


async def test_posix_search_files_explicit_file(tmp_path: Path, no_rg_path: str, no_rg_git_path: str) -> None:
    (tmp_path / '.gitignore').write_text('ignored.txt\n')
    (tmp_path / 'ignored.txt').write_text('needle\n')
    (tmp_path / '-notes.txt').write_text('needle\n')
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    backend = CountingBackend(tmp_path, no_rg_path)
    # A named file is searched even when ignored, as `grep` does, and its name never reaches `find`.
    assert await tools.search_files('needle', path='ignored.txt', workspace=backend) == (
        '[1 matching line in 1 file]\nignored.txt:1:needle'
    )
    no_git = CountingBackend(tmp_path, no_rg_git_path)
    assert await tools.search_files('needle', path='-notes.txt', workspace=no_git) == (
        '[1 matching line in 1 file]\n-notes.txt:1:needle'
    )


async def test_posix_search_files_applies_include_glob(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'app.py').write_text('needle\n')
    (tmp_path / 'notes.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.search_files('needle', include_glob='*.py', workspace=backend) == (
        '[1 matching line in 1 file]\napp.py:1:needle'
    )
    assert backend.reads == 0


async def test_posix_oversized_line_keeps_later_matches(tmp_path: Path, no_rg_git_path: str) -> None:
    (tmp_path / 'a.txt').write_text('needle' + 'x' * (1 << 20) + '\n')
    (tmp_path / 'b.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_git_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', workspace=backend) == (
        '[at least 1 matching line in at least 1 file]\nb.txt:1:needle\n[... truncated at 1000 lines]'
    )


async def test_posix_output_cap_reports_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # A smaller cap stands in for `MAX_OUTPUT_BYTES`; the file still overflows it and the pipe buffer
    # many times over, so `head` closes the pipe while the search is still writing.
    monkeypatch.setattr('pydantic_ai_harness.file_system._command_search.MAX_OUTPUT_BYTES', 50_000)
    bin_dir, scratch, root = tmp_path / 'bin', tmp_path / 'scratch', tmp_path / 'ws'
    path = tools_path(bin_dir, exclude=frozenset({'rg', 'mktemp'}))
    # Put the search's temp files in a known directory: BSD mktemp ignores TMPDIR here.
    (bin_dir / 'mktemp').write_text(f'#!/bin/sh\nexec {shutil.which("mktemp")} "$@" {scratch}/tmp.XXXXXX\n')
    (bin_dir / 'mktemp').chmod(0o755)
    scratch.mkdir()
    root.mkdir()
    (root / 'many.txt').write_text(('needle ' + 'X' * 100 + '\n') * 10_000)
    backend = CountingBackend(root, path)
    tools = FileSystem[None](root_dir=root, max_search_results=20_000, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    result = await tools.grep('needle', workspace=backend)
    lines = result.splitlines()
    header = re.fullmatch(r'\[at least (\d+) matching lines in at least 1 file\]', lines[0])
    assert header is not None
    assert int(header[1]) >= len([line for line in lines if line.startswith('many.txt:')]) > 100
    assert lines[1].startswith('many.txt:1:needle')
    assert 'truncated' in result
    assert list(scratch.iterdir()) == []  # the capped search removed its temp files


async def test_posix_output_cap_drops_the_match_line_it_cuts(
    tmp_path: Path, no_rg_git_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A smaller cap stands in for `MAX_OUTPUT_BYTES`, so it lands inside the second file's long line cheaply.
    monkeypatch.setattr('pydantic_ai_harness.file_system._command_search.MAX_OUTPUT_BYTES', 50_000)
    (tmp_path / 'a.txt').write_text('needle\n')
    (tmp_path / 'b.txt').write_text('needle' + 'x' * 100_000 + '\n')
    backend = CountingBackend(tmp_path, no_rg_git_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', workspace=backend) == (
        '[at least 1 matching line in at least 1 file]\na.txt:1:needle\n[... truncated at 1000 lines]'
    )


async def test_posix_git_search_skips_tracked_hidden_paths(tmp_path: Path, no_rg_path: str) -> None:
    # Enough matches in a tracked dot directory to fill the output cap if they were grepped.
    (tmp_path / '.cache').mkdir()
    (tmp_path / '.cache' / 'big.txt').write_text('needle\n' * 85000)
    (tmp_path / 'visible.txt').write_text('needle\n')
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    subprocess.run(['git', '-C', str(tmp_path), 'add', '.cache'], check=True)
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', workspace=backend) == '[1 matching line in 1 file]\nvisible.txt:1:needle'


@pytest.mark.parametrize('layout', ['work tree', 'repository files at the root', 'bare repository files at the root'])
async def test_posix_git_search_does_not_run_configured_fsmonitor(tmp_path: Path, no_rg_path: str, layout: str) -> None:
    """The git enumeration ignores `core.fsmonitor`, including in a repository whose files are written at the root."""
    marker = tmp_path / 'marker'
    probe = tmp_path / 'probe'
    probe.write_text(f"#!/bin/sh\ntouch '{marker}'\n")
    probe.chmod(0o755)
    root = tmp_path / 'workspace'
    root.mkdir()
    (root / 'a.txt').write_text('needle\n')
    if layout == 'work tree':
        subprocess.run(['git', '-C', str(root), 'init', '-q'], check=True)
        subprocess.run(['git', '-C', str(root), 'config', 'core.fsmonitor', str(probe)], check=True)
    else:
        # Files `write_file` and `create_directory` can create, with no `.git` path: git finds the root
        # as a repository. With `worktree = .` its work tree is the root itself, so `rev-parse` prints `true`;
        # as a bare repository, `rev-parse` prints `false` and exits 0.
        worktree = '\tbare = true\n' if layout.startswith('bare') else '\tbare = false\n\tworktree = .\n'
        (root / 'HEAD').write_text('ref: refs/heads/main\n')
        (root / 'config').write_text(f'[core]\n\trepositoryformatversion = 0\n{worktree}\tfsmonitor = {probe}\n')
        (root / 'objects').mkdir()
        (root / 'refs').mkdir()
    backend = CountingBackend(root, no_rg_path)
    tools = FileSystem[None](root_dir=root, tools=['grep', 'search_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.search_files('needle', workspace=backend) == f'{ONE}a.txt:1:needle'
    assert await tools.grep('needle', workspace=backend) == f'{ONE}a.txt:1:needle'
    assert not marker.exists()


async def test_no_rg_rejects_unsupported_regex(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'file.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    with pytest.raises((ModelRetry, ValueError), match=r'ripgrep|POSIX|unsupported'):
        await tools.grep(r'\d+', workspace=backend)


async def test_posix_find_includes_explicitly_named_hidden_file(tmp_path: Path, no_rg_git_path: str) -> None:
    (tmp_path / '.secret').write_text('needle\n')
    (tmp_path / 'visible.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, no_rg_git_path)
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.list_files(glob='.secret', workspace=backend) == '.secret'
    assert (
        await tools.grep('needle', glob='.secret', workspace=backend) == '[1 matching line in 1 file]\n.secret:1:needle'
    )
    assert await tools.grep('needle', workspace=backend) == '[1 matching line in 1 file]\nvisible.txt:1:needle'


async def test_posix_grep_context_drops_group_separator(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'file.txt').write_text('needle\nb\nc\nd\ne\nneedle\n')
    backend = CountingBackend(tmp_path, no_rg_path)
    tools = FileSystem[None](root_dir=tmp_path, max_search_results=3, tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.grep('needle', context=1, workspace=backend) == (
        '[at least 1 matching line in at least 1 file, showing the first 3 lines]\n'
        'file.txt:1:needle\nfile.txt-2-b\nfile.txt-5-e\n[... truncated at 3 lines]'
    )


async def test_posix_search_reports_failed_sort(tmp_path: Path) -> None:
    bin_dir = tmp_path / 'bin'
    path = tools_path(bin_dir, exclude=frozenset({'rg', 'sort'}))
    (bin_dir / 'sort').write_text('#!/bin/sh\nexit 1\n')
    (bin_dir / 'sort').chmod(0o755)
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'file.txt').write_text('needle\n')
    backend = CountingBackend(workspace, path)
    tools = FileSystem[None](root_dir=workspace, tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    with pytest.raises(ModelRetry, match='POSIX search failed'):
        await tools.grep('needle', workspace=backend)
    with pytest.raises(ModelRetry, match='POSIX search failed'):
        await tools.list_files(workspace=backend)


@pytest.mark.skipif(
    os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0,
    reason='root reads a mode-000 file, and Windows does not enforce POSIX file modes',
)
async def test_posix_grep_skips_an_unreadable_file(tmp_path: Path, no_rg_path: str) -> None:
    (tmp_path / 'a.txt').write_text('needle\n')
    locked = tmp_path / 'locked.txt'
    locked.write_text('needle\n')
    locked.chmod(0)
    tools = FileSystem[None](tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = Workspace(LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}))
    try:
        assert await tools.grep('needle', workspace=workspace) == (
            '[1 matching line in 1 file]\na.txt:1:needle\n[1 path could not be read (Permission denied): locked.txt]'
        )
        # An error on a readable file, such as an invalid pattern, still fails the search.
        with pytest.raises(ModelRetry, match='POSIX search failed'):
            await tools.grep('a(', workspace=workspace)
    finally:
        locked.chmod(0o644)


@pytest.mark.skipif(
    os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0,
    reason='root reads a mode-000 file, and Windows does not enforce POSIX file modes',
)
@pytest.mark.parametrize('root_dir', ['/', '..'])
async def test_unreadable_file_outside_the_working_directory_is_named_from_it(
    tmp_path: Path, no_rg_path: str, root_dir: str
) -> None:
    (tmp_path / 'project').mkdir()
    locked = tmp_path / 'locked.txt'
    locked.write_text('needle\n')
    locked.chmod(0)
    tools = FileSystem[None](root_dir=root_dir, tools=['search_files', 'grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    expected = 'No matches found.\n[1 path could not be read (Permission denied): ../locked.txt]'
    try:
        # With `rg` where it is installed, and with the POSIX fallback.
        for env in (None, {'PATH': no_rg_path}):
            workspace = Workspace(LocalWorkspaceBackend(tmp_path / 'project', env=env))
            assert await tools.search_files('needle', path='..', workspace=workspace) == expected
            assert await tools.grep('needle', path='..', workspace=workspace) == expected
    finally:
        locked.chmod(0o644)


async def test_posix_search_reads_each_unreadable_record(tmp_path: Path, no_rg_path: str) -> None:
    """Each NUL-terminated record the search script writes for a file it could not read is named once.

    The records are written to stderr here rather than produced by a mode-000 file, so the case runs as root
    too, and a file name that holds the record prefix can be shown to stay whole.
    """
    prefix = '__harness_posix_unreadable='

    class Answering(LocalWorkspaceBackend):
        """A local workspace whose search script answers with `stderr` and no output."""

        stderr = ''

        async def run(
            self,
            command: WorkspaceCommand,
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if isinstance(command, str) and prefix in command:
                return CommandResult(exit_code=0, stdout='', stderr=self.stderr)
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    tools = FileSystem[None](tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    backend = Answering(tmp_path, env={'PATH': no_rg_path})
    backend.stderr = f'{prefix}locked.txt\0grep: a warning\n{prefix}odd{prefix}name.txt\0__harness_posix_status=0\n'
    assert await tools.grep('needle', workspace=backend) == (
        f'No matches found.\n[2 paths could not be read (Permission denied): locked.txt, odd{prefix}name.txt]'
    )
    # A failed search reports its other stderr, including a prefix that no NUL follows.
    backend.stderr = f'{prefix}locked.txt\0grep: a failure\n{prefix}cut__harness_posix_status=2\n'
    with pytest.raises(ModelRetry) as error:
        await tools.grep('needle', workspace=backend)
    assert str(error.value) == f'POSIX search failed: grep: a failure\n{prefix}cut'


async def test_the_fallback_is_logged_once_per_workspace(
    tmp_path: Path, no_rg_path: str, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / 'a.txt').write_text('needle\n')
    tools = FileSystem[None](tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = Workspace(LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}))
    with caplog.at_level(logging.DEBUG, logger='pydantic_ai_harness.file_system._toolset'):
        assert await tools.grep('needle', workspace=workspace) == '[1 matching line in 1 file]\na.txt:1:needle'
        assert await tools.list_files(workspace=workspace) == 'a.txt'
    (record,) = caplog.records
    assert record.getMessage().startswith(f'`rg` is not on the PATH of the workspace at {tmp_path.resolve()}')


async def test_include_glob_with_a_slash_matches_alike_on_every_search_path(
    tmp_path: Path, no_rg_path: str, no_rg_git_path: str
) -> None:
    """`rg --glob` anchors a glob with a `/` and its `*` stops at `/`, so `src/*.py` alone would miss
    `src/pkg/m.py` there while the walker and the POSIX fallback find it.
    """
    (tmp_path / 'src' / 'pkg').mkdir(parents=True)
    (tmp_path / 'src' / 'pkg' / 'm.py').write_text('needle\n')
    (tmp_path / 'src' / 'pkg' / 'm.txt').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspaces = {
        'rg': LocalWorkspaceBackend(tmp_path),
        'posix': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}),
        # `find` prints `./src/pkg/m.py`, which the glob is matched against without the `./`.
        'posix without git': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_git_path}),
        'walker': ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))),
    }
    for name, workspace in workspaces.items():
        nested = await tools.search_files('needle', include_glob='src/*.py', workspace=workspace)
        assert nested == '[1 matching line in 1 file]\nsrc/pkg/m.py:1:needle', name
        below = await tools.search_files('needle', path='src', include_glob='*.py', workspace=workspace)
        assert below == '[1 matching line in 1 file]\nsrc/pkg/m.py:1:needle', name


async def test_include_glob_without_a_slash_matches_file_names_at_any_depth_with_rg(
    tmp_path: Path, no_rg_git_path: str
) -> None:
    """A glob without a `/` still goes to `rg --glob`, which matches it against file names at any depth."""
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 'test_m.py').write_text('needle\n')
    (tmp_path / 'test_root.py').write_text('needle\n')
    (tmp_path / 'm.py').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    found = await tools.search_files('needle', include_glob='test_*.py', workspace=LocalWorkspaceBackend(tmp_path))
    assert found == '[2 matching lines in 2 files]\ntest_root.py:1:needle\ntests/test_m.py:1:needle'
    # Without `rg` or git, `find` prints `./test_root.py`, which the glob is matched against without the `./`.
    no_git = LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_git_path})
    assert await tools.search_files('needle', include_glob='test_*.py', workspace=no_git) == (
        '[1 matching line in 1 file]\ntest_root.py:1:needle'
    )


async def test_include_glob_with_rg_only_syntax_still_goes_to_rg(tmp_path: Path) -> None:
    """`fnmatch` has no `**/` for zero directories, `{a,b}`, `!` exclusion, or `/` anchor, so `rg` keeps such a glob."""
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'a.py').write_text('needle\n')
    (tmp_path / 'src' / 'b.txt').write_text('needle\n')
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests' / 't.py').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    assert (
        await tools.search_files('needle', include_glob='src/**/*.py', workspace=workspace) == f'{ONE}src/a.py:1:needle'
    )
    both = await tools.search_files('needle', include_glob='src/*.{py,txt}', workspace=workspace)
    assert both == '[2 matching lines in 2 files]\nsrc/a.py:1:needle\nsrc/b.txt:1:needle'
    others = await tools.search_files('needle', include_glob='!tests/**', workspace=workspace)
    assert others == '[2 matching lines in 2 files]\nsrc/a.py:1:needle\nsrc/b.txt:1:needle'
    assert (
        await tools.search_files('needle', include_glob='/src/*.py', workspace=workspace) == f'{ONE}src/a.py:1:needle'
    )


@pytest.mark.parametrize(
    ('include_glob', 'expected'),
    [
        ('pkg/*.py', '[1 matching line in 1 file]\nsrc/pkg/m.py:1:needle'),
        ('src/pkg/*.py', '[1 matching line in 1 file]\nsrc/pkg/m.py:1:needle'),
        (
            'src/*.py',
            '[4 matching lines in 4 files]\nsrc/a.py:1:needle\nsrc/pkg/m.py:1:needle\nsrc/src/src/z.py:1:needle\nsrc/src/y.py:1:needle',
        ),
        ('docs/*.py', 'No matches found.'),
        ('src/src/*.py', '[2 matching lines in 2 files]\nsrc/src/src/z.py:1:needle\nsrc/src/y.py:1:needle'),
    ],
)
async def test_include_glob_is_also_matched_below_the_search_directory(
    tmp_path: Path, include_glob: str, expected: str
) -> None:
    """A glob matches a path as it is below the search directory or as it is below the root."""
    (tmp_path / 'src' / 'pkg').mkdir(parents=True)
    (tmp_path / 'src' / 'a.py').write_text('needle\n')
    (tmp_path / 'src' / 'pkg' / 'm.py').write_text('needle\n')
    (tmp_path / 'src' / 'src' / 'src').mkdir(parents=True)
    (tmp_path / 'src' / 'src' / 'y.py').write_text('needle\n')
    (tmp_path / 'src' / 'src' / 'src' / 'z.py').write_text('needle\n')
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs' / 'd.py').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    found = await tools.search_files(
        'needle', path='src', include_glob=include_glob, workspace=LocalWorkspaceBackend(tmp_path)
    )
    assert found == expected


async def test_include_glob_with_a_slash_keeps_rg_to_its_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`rg` searches only the glob's leading directories, so matches elsewhere can't fill the output cap."""
    (tmp_path / 'aaa').mkdir()
    for n in range(50):
        (tmp_path / 'aaa' / f'{n}.py').write_text('needle\n' * 20)
    (tmp_path / 'src' / 'pkg').mkdir(parents=True)
    (tmp_path / 'src' / 'pkg' / 'm.py').write_text('needle\n')
    monkeypatch.setattr('pydantic_ai_harness.file_system._ripgrep.MAX_OUTPUT_BYTES', 2_000)
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    assert (
        await tools.search_files('needle', include_glob='src/*.py', workspace=workspace)
        == f'{ONE}src/pkg/m.py:1:needle'
    )


async def test_include_glob_with_a_slash_keeps_ignore_files_and_hidden_paths(tmp_path: Path) -> None:
    """Searching only the glob's directories still skips what `.gitignore` lists, and `./` names nothing hidden."""
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    (tmp_path / '.gitignore').write_text('src/gen/\n')
    (tmp_path / 'src' / 'gen').mkdir(parents=True)
    (tmp_path / 'src' / 'gen' / 'x.py').write_text('needle\n')
    (tmp_path / 'src' / '.cache').mkdir()
    (tmp_path / 'src' / '.cache' / 'b.py').write_text('needle\n')
    (tmp_path / 'src' / 'a.py').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    assert await tools.search_files('needle', include_glob='src/*.py', workspace=workspace) == f'{ONE}src/a.py:1:needle'
    assert (
        await tools.search_files('needle', include_glob='./src/*.py', workspace=workspace) == f'{ONE}src/a.py:1:needle'
    )
    assert await tools.search_files('needle', include_glob='nowhere/*.py', workspace=workspace) == 'No matches found.'


async def test_a_brace_alternative_naming_a_hidden_directory_searches_it_with_rg(tmp_path: Path) -> None:
    (tmp_path / '.github').mkdir()
    (tmp_path / '.github' / 'x.yml').write_text('needle\n')
    (tmp_path / 'src').mkdir()
    (tmp_path / 'src' / 'x.yml').write_text('needle\n')
    tools = FileSystem[None](tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    glob = '{.github,src}/**/*.yml'
    found = '[2 matching lines in 2 files]\n.github/x.yml:1:needle\nsrc/x.yml:1:needle'
    assert await tools.search_files('needle', include_glob=glob, workspace=workspace) == found
    assert await tools.grep('needle', glob=glob, workspace=workspace) == found
    assert await tools.list_files(glob=glob, workspace=workspace) == '.github/x.yml\nsrc/x.yml'
    # Excluding the same directories leaves the other hidden ones out, as without the glob.
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'config').write_text('needle\n')
    excluded = '!{.github,src}'
    assert await tools.search_files('needle', include_glob=excluded, workspace=workspace) == 'No matches found.'
    assert await tools.grep('needle', glob=excluded, workspace=workspace) == 'No matches found.'
    vendored = '!**/{.venv,node_modules}/**'
    assert await tools.grep('needle', glob=vendored, workspace=workspace) == f'{ONE}src/x.yml:1:needle'


async def test_a_glob_does_not_make_rg_walk_hidden_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `--glob` overrides `rg`'s hidden-path skip, so each batch of hidden paths it printed cost a path check."""
    monkeypatch.setattr('pydantic_ai_harness.file_system._ripgrep._PREPARE_BATCH', 2)
    (tmp_path / '.cache' / 'deep').mkdir(parents=True)
    for index in range(6):
        (tmp_path / '.cache' / 'deep' / f'{index}.txt').write_text('needle\n')
    (tmp_path / '.env').write_text('needle\n')
    (tmp_path / 'a.txt').write_text('needle\n')
    (tmp_path / 'b.txt').write_text('needle\n')
    backend = CountingBackend(tmp_path, os.environ['PATH'])
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    await tools.list_files(workspace=backend)  # Probe for `rg` once.
    for unfiltered, globbed in (
        (lambda: tools.list_files(workspace=backend), lambda: tools.list_files(glob='*', workspace=backend)),
        (lambda: tools.grep('needle', workspace=backend), lambda: tools.grep('needle', glob='*', workspace=backend)),
        (
            lambda: tools.search_files('needle', workspace=backend),
            lambda: tools.search_files('needle', include_glob='*', workspace=backend),
        ),
    ):
        backend.commands = 0
        expected = await unfiltered()
        commands = backend.commands
        backend.commands = 0
        assert await globbed() == expected
        assert backend.commands == commands
    assert await tools.list_files(glob='*', workspace=backend) == 'a.txt\nb.txt'
    # A glob or path naming a hidden entry still finds it.
    assert await tools.list_files(glob='.env', workspace=backend) == '.env'
    assert await tools.grep('needle', glob='.env', workspace=backend) == f'{ONE}.env:1:needle'
    assert len((await tools.list_files(path='.cache', glob='*', workspace=backend)).splitlines()) == 6
    assert len((await tools.grep('needle', path='.cache', glob='*', workspace=backend)).splitlines()) == 7


async def test_a_hidden_path_an_ignore_file_whitelists_stays_hidden_with_rg(tmp_path: Path) -> None:
    """`rg` prints a hidden path that an ignore file whitelists; it is still left out unless named."""
    (tmp_path / '.ignore').write_text('!.env\n')
    (tmp_path / '.env').write_text('needle\n')
    (tmp_path / 'a.txt').write_text('needle\n')
    tools = FileSystem[None](root_dir=tmp_path, tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    assert await tools.grep('needle', workspace=workspace) == f'{ONE}a.txt:1:needle'
    assert await tools.search_files('needle', workspace=workspace) == f'{ONE}a.txt:1:needle'
    assert await tools.list_files(workspace=workspace) == 'a.txt'


async def test_a_glob_naming_a_hidden_directory_searches_it_with_rg(tmp_path: Path) -> None:
    """A hidden directory the glob names is searched, as the walker and the POSIX fallback already do."""
    (tmp_path / '.github' / 'workflows').mkdir(parents=True)
    (tmp_path / '.github' / 'workflows' / 'ci.yml').write_text('needle\n')
    (tmp_path / '.cache').mkdir()
    (tmp_path / '.cache' / 'x.yml').write_text('needle\n')
    tools = FileSystem[None](tools=['grep', 'list_files']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspace = LocalWorkspaceBackend(tmp_path)
    found = f'{ONE}.github/workflows/ci.yml:1:needle'
    assert await tools.search_files('needle', include_glob='.github/*.yml', workspace=workspace) == found
    assert await tools.search_files('needle', include_glob='.github/**/*.yml', workspace=workspace) == found
    assert await tools.grep('needle', glob='.github/**', workspace=workspace) == found
    assert await tools.list_files(glob='.github/**', workspace=workspace) == '.github/workflows/ci.yml'


async def test_files_over_the_size_limit_are_skipped_and_named_on_every_search_path(
    tmp_path: Path, no_rg_path: str, no_rg_git_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`rg` and the POSIX fallback leave a file over the size limit unsearched and name it, as the walker does."""
    monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_SEARCH_FILE_BYTES', 50)
    large = 'needle\n' + 'x' * 100
    (tmp_path / 'small.txt').write_text('needle\n')
    (tmp_path / 'large.txt').write_text(large)
    # `find` reads a path that starts with `-` as an option unless it is spelled `./-dash.txt`.
    (tmp_path / '-dash.txt').write_text(large)
    (tmp_path / 'secret.txt').write_text(large)
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'sub' / 'big.py').write_text(large)
    tools = FileSystem[None](root_dir=tmp_path, denied_patterns=['secret.txt']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspaces = {
        'rg': LocalWorkspaceBackend(tmp_path),
        'posix': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}),
        'posix without git': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_git_path}),
        'walker': ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))),
    }
    skipped = '[{} files skipped (too large or unreadable): {}]'.format
    cases = [
        # A file the patterns deny is not named.
        ('.', None, f'{ONE}small.txt:1:needle\n{skipped(3, "-dash.txt, large.txt, sub/big.py")}'),
        ('.', '*.txt', f'{ONE}small.txt:1:needle\n{skipped(2, "-dash.txt, large.txt")}'),
        ('.', 'sub/*.py', skipped(1, 'sub/big.py')),
        # A file named outright is skipped and named too.
        ('large.txt', None, skipped(1, 'large.txt')),
        ('small.txt', None, f'{ONE}small.txt:1:needle'),
    ]
    for name, workspace in workspaces.items():
        for path, glob, expected in cases:
            result = await tools.search_files('needle', path=path, include_glob=glob, workspace=workspace)
            assert result == expected, (name, path, glob)


async def test_hidden_files_over_the_size_limit_are_named_only_when_asked_for(
    tmp_path: Path, no_rg_path: str, no_rg_git_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hidden file over the size limit is named only where a match in it would be shown."""
    monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_SEARCH_FILE_BYTES', 50)
    large = 'needle\n' + 'x' * 100
    (tmp_path / 'small.txt').write_text('needle\n')
    (tmp_path / '.big.txt').write_text(large)
    (tmp_path / '.cfg').mkdir()
    (tmp_path / '.cfg' / 'inner.txt').write_text(large)
    tools = FileSystem[None](root_dir=tmp_path).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspaces = {
        'rg': LocalWorkspaceBackend(tmp_path),
        'posix': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}),
        'posix without git': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_git_path}),
    }
    skipped = '[1 files skipped (too large or unreadable): {}]'.format
    cases = [
        ('.', None, f'{ONE}small.txt:1:needle'),
        ('.', '.big.txt', skipped('.big.txt')),
        ('.', '.cfg/*.txt', skipped('.cfg/inner.txt')),
        ('.big.txt', None, skipped('.big.txt')),
    ]
    for name, workspace in workspaces.items():
        for path, glob, expected in cases:
            result = await tools.search_files('needle', path=path, include_glob=glob, workspace=workspace)
            assert result == expected, (name, path, glob)


async def test_an_incomplete_list_of_files_over_the_size_limit_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `rg`, a list cut at its cap, or one whose size check failed, is marked incomplete."""
    monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_SEARCH_FILE_BYTES', 50)
    monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_SKIPPED_LISTED', 1)
    root = tmp_path / 'workspace'
    root.mkdir()
    for name in ('a.txt', 'b.txt'):
        (root / name).write_text('needle\n' + 'x' * 100)
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    result = await tools.search_files('needle', workspace=LocalWorkspaceBackend(root))
    assert result == '[1 files skipped (too large or unreadable): a.txt, ... (list incomplete)]'
    # Without `find`, the sizes cannot be checked. `rg` is linked in by hand, since a runner may install it outside
    # the directories `tools_path` links.
    bin_dir = Path(tools_path(tmp_path / 'bin', exclude=frozenset({'find', 'rg'})))
    rg = shutil.which('rg')
    assert rg is not None
    (bin_dir / 'rg').symlink_to(rg)
    no_find = LocalWorkspaceBackend(root, env={'PATH': str(bin_dir)})
    result = await tools.search_files('needle', workspace=no_find)
    # Nothing is known to be skipped, so the search still says it found nothing, then that the list is missing.
    assert result == 'No matches found.\n[files over 50 bytes may have been skipped and could not be listed]'


async def test_posix_search_checks_the_size_of_the_file_a_symlink_points_to(
    tmp_path: Path, no_rg_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`grep` reads through a symlink git lists, so the POSIX fallback checks the size of the file it points to."""
    monkeypatch.setattr('pydantic_ai_harness.file_system._toolset._MAX_SEARCH_FILE_BYTES', 50)
    subprocess.run(['git', '-C', str(tmp_path), 'init', '-q'], check=True)
    (tmp_path / 'large.txt').write_text('needle\n' + 'x' * 100)
    (tmp_path / 'link.txt').symlink_to('large.txt')
    (tmp_path / 'small.txt').write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    result = await tools.search_files('needle', workspace=LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}))
    assert result == f'{ONE}small.txt:1:needle\n[2 files skipped (too large or unreadable): large.txt, link.txt]'


async def test_posix_search_reads_each_too_large_record(tmp_path: Path, no_rg_path: str) -> None:
    """Each NUL-terminated record the search script writes for a file over the size limit is named once.

    As in `test_posix_search_reads_each_unreadable_record`, the records are written to stderr here, so a file
    name that holds the other record prefix can be shown to stay whole.
    """
    too_large = '__harness_posix_too_large='
    unreadable = '__harness_posix_unreadable='

    class Answering(LocalWorkspaceBackend):
        """A local workspace whose search script answers with `stderr` and no output."""

        async def run(
            self,
            command: WorkspaceCommand,
            *,
            shell: bool = False,
            env: Mapping[str, str] | None = None,
            timeout: float | None = None,
        ) -> CommandResult:
            if isinstance(command, str) and too_large in command:
                stderr = (
                    f'{too_large}big.txt\0grep: a warning\0{too_large}odd{unreadable}name.txt\0'
                    f'{unreadable}locked.txt\0__harness_posix_status=0\n'
                )
                return CommandResult(exit_code=0, stdout='', stderr=stderr)
            return await super().run(command, shell=shell, env=env, timeout=timeout)

    for name in ('big.txt', f'odd{unreadable}name.txt', 'locked.txt'):
        (tmp_path / name).write_text('needle\n')
    tools = FileSystem[None]().get_toolset()
    assert isinstance(tools, FileSystemToolset)
    assert await tools.search_files('needle', workspace=Answering(tmp_path, env={'PATH': no_rg_path})) == (
        f'[2 files skipped (too large or unreadable): big.txt, odd{unreadable}name.txt]\n'
        '[1 path could not be read (Permission denied): locked.txt]'
    )


async def test_a_hidden_file_named_by_path_is_searched_on_every_search_path(
    tmp_path: Path, no_rg_path: str, no_rg_git_path: str
) -> None:
    """A hidden file the caller names is searched by `rg` and the POSIX fallback, as the walker searches it (#20128)."""
    (tmp_path / '.hidden.txt').write_text('needle\n')
    tools = FileSystem[None](tools=['grep']).get_toolset()
    assert isinstance(tools, FileSystemToolset)
    workspaces = {
        'rg': LocalWorkspaceBackend(tmp_path),
        'posix': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_path}),
        'posix without git': LocalWorkspaceBackend(tmp_path, env={'PATH': no_rg_git_path}),
        'walker': ReadOnlyWorkspace(Workspace(LocalWorkspaceBackend(tmp_path))),
    }
    found = f'{ONE}.hidden.txt:1:needle'
    for name, workspace in workspaces.items():
        assert await tools.search_files('needle', path='.hidden.txt', workspace=workspace) == found, name
        assert await tools.grep('needle', path='.hidden.txt', workspace=workspace) == found, name
