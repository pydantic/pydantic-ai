"""Finding Git on Windows, and platform-specific process-tree cleanup; real Git descendants are tested in test_plugin_git."""

import asyncio
import os
import signal
import subprocess
from pathlib import Path

import pytest

from pydantic_ai_pax.runtime.processes import (
    absolute_program,
    git_executable,
    kill_process_tree,
    program_executable,
    shadowing_program,
)


class StubProcess(asyncio.subprocess.Process):
    def __init__(self, *, code: int = 0, missing: bool = False) -> None:
        self.pid = 12345
        self.code = code
        self.missing = missing
        self.killed = False

    @property
    def returncode(self) -> int:
        return self.code

    async def wait(self) -> int:
        return self.code

    def kill(self) -> None:
        self.killed = True
        if self.missing:
            raise ProcessLookupError


class StubTransport(asyncio.SubprocessTransport):
    def __init__(self, process: StubProcess) -> None:
        self.process = process

    def get_pid(self) -> int:
        return self.process.pid

    def kill(self) -> None:
        self.process.kill()


@pytest.mark.parametrize('as_transport', [False, True])
@pytest.mark.parametrize('missing', [False, True])
async def test_posix_process_group(monkeypatch: pytest.MonkeyPatch, missing: bool, as_transport: bool) -> None:
    signals: list[tuple[int, int]] = []

    def killpg(pid: int, signum: int) -> None:
        signals.append((pid, signum))
        if missing:
            raise ProcessLookupError

    monkeypatch.setattr('pydantic_ai_pax.runtime.processes.sys.platform', 'linux')
    monkeypatch.setattr('pydantic_ai_pax.runtime.processes.os.killpg', killpg, raising=False)
    process = StubProcess()
    await kill_process_tree(StubTransport(process) if as_transport else process)
    assert signals == [(12345, signal.SIGKILL)]


@pytest.mark.parametrize('as_transport', [False, True])
@pytest.mark.parametrize('outcome', ['success', 'failure', 'missing_executable'])
@pytest.mark.parametrize('missing', [False, True])
async def test_windows_process_tree(
    monkeypatch: pytest.MonkeyPatch, outcome: str, missing: bool, as_transport: bool
) -> None:
    process = StubProcess(missing=missing)

    async def taskkill(program: str, *args: str, stdin: int, stdout: int, stderr: int) -> StubProcess:
        assert program == r'D:\Win\System32\taskkill.exe'
        assert args == ('/PID', '12345', '/T', '/F')
        assert stdin == stdout == stderr == subprocess.DEVNULL
        if outcome == 'missing_executable':
            raise FileNotFoundError
        return StubProcess(code=0 if outcome == 'success' else 1)

    monkeypatch.setenv('SystemRoot', r'D:\Win')
    monkeypatch.setattr('pydantic_ai_pax.runtime.processes.sys.platform', 'win32')
    monkeypatch.setattr('pydantic_ai_pax.runtime.processes.asyncio.create_subprocess_exec', taskkill)
    await kill_process_tree(StubTransport(process) if as_transport else process)
    assert process.killed is (outcome != 'success')


def test_windows_lookup_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each `PATH` directory in turn, and within one, `PATHEXT` in order when asked for, else only `NAME.exe`."""
    first, second = tmp_path / 'first', tmp_path / 'second'
    for directory, names in ((first, ('tool.cmd', 'both.cmd', 'both.exe')), (second, ('tool.exe',))):
        directory.mkdir()
        for name in names:
            (directory / name).touch()
    monkeypatch.setenv('PATH', os.pathsep.join((str(first), str(second))))
    monkeypatch.setenv('PATHEXT', '.COM;.EXE;.BAT;.CMD')
    assert program_executable('tool', pathext=True, windows=True) == str(first.resolve() / 'tool.cmd')
    assert program_executable('both', pathext=True, windows=True) == str(first.resolve() / 'both.exe')
    assert program_executable('tool.exe', pathext=True, windows=True) == str(second.resolve() / 'tool.exe')
    assert program_executable('tool', windows=True) == str(second.resolve() / 'tool.exe'), (
        'Windows itself appends only .exe'
    )
    assert program_executable('tool.cmd', windows=True) == str(first.resolve() / 'tool.cmd')
    monkeypatch.delenv('PATHEXT')
    assert program_executable('tool', pathext=True, windows=True) == str(first.resolve() / 'tool.cmd')
    assert program_executable('tool', pathext=True, windows=False) == 'tool'
    assert program_executable('C:tool.exe', windows=True) == str(second.resolve() / 'tool.exe'), (
        'a drive alone is no folder: Windows reads the name from the working directory of that drive'
    )


def test_windows_git_ignores_working_directory_and_relative_path_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'git.exe').write_text('untrusted')
    (workspace / 'bin').mkdir()
    (workspace / 'bin' / 'git.exe').write_text('untrusted relative PATH entry')
    empty = tmp_path / 'empty'
    empty.mkdir()
    not_directory = tmp_path / 'file'
    not_directory.touch()
    trusted = tmp_path / 'trusted'
    trusted.mkdir()
    (trusted / 'git.exe').write_text('trusted')
    later = tmp_path / 'later'
    later.mkdir()
    (later / 'git.exe').write_text('later PATH entry')
    monkeypatch.chdir(workspace)
    monkeypatch.setenv(
        'PATH',
        os.pathsep.join(
            (
                '',
                '.',
                str(workspace),
                'bin',
                str(tmp_path / 'missing'),
                str(not_directory),
                str(empty),
                str(trusted),
                str(later),
            )
        ),
    )
    assert git_executable(windows=True) == str(trusted.resolve() / 'git.exe')


def _make_kubectl(directory: Path) -> Path:
    directory.mkdir(parents=True)
    kubectl = directory / 'kubectl'
    kubectl.write_text('#!/bin/sh\n')
    kubectl.chmod(0o755)
    return kubectl


@pytest.mark.skipif(os.name == 'nt', reason='POSIX `execvp` semantics')
def test_absolute_program_skips_a_relative_path_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A relative entry such as `.` is skipped, so the working directory can't supply the program.

    Not a VCR test: program lookup reads local `PATH` and files, with no model request.
    """
    planted = _make_kubectl(tmp_path / 'planted')
    trusted = _make_kubectl(tmp_path / 'trusted')
    monkeypatch.chdir(planted.parent)
    # Only a relative entry (`.`, the working directory holding `planted`) and an empty one, both skipped.
    monkeypatch.setenv('PATH', os.pathsep.join(['.', '']))
    assert absolute_program('kubectl', windows=False) is None
    monkeypatch.setenv('PATH', os.pathsep.join(['.', str(trusted.parent)]))
    assert absolute_program('kubectl', windows=False) == str(trusted)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX `execvp` semantics')
def test_shadowing_program_returns_what_a_relative_entry_would_run_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`execvp` runs the first `PATH` entry that has the program, so a relative one ahead of the absolute wins.

    Not a VCR test: program lookup reads local `PATH` and files, with no model request.
    """
    work = tmp_path / 'work'
    relative = _make_kubectl(work / 'rel')
    absolute = _make_kubectl(tmp_path / 'bin')
    monkeypatch.chdir(work)
    # A relative entry (and an empty one, which means the working directory) ahead of the absolute one shadows it.
    monkeypatch.setenv('PATH', os.pathsep.join(['rel', str(absolute.parent)]))
    assert shadowing_program('kubectl', windows=False) == os.path.join('rel', 'kubectl')
    monkeypatch.chdir(relative.parent)
    monkeypatch.setenv('PATH', os.pathsep.join(['', str(absolute.parent)]))
    assert shadowing_program('kubectl', windows=False) == os.path.join(os.curdir, 'kubectl')


@pytest.mark.skipif(os.name == 'nt', reason='POSIX `execvp` semantics')
def test_shadowing_program_returns_what_an_absolute_entry_inside_the_working_directory_would_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absolute entry inside the working directory, or an alias of it, is the working directory's to plant in.

    Not a VCR test: program lookup reads local `PATH` and files, with no model request.
    """
    work = tmp_path / 'work'
    inside = _make_kubectl(work / 'bin')
    outside = _make_kubectl(tmp_path / 'bin')
    monkeypatch.chdir(work)
    monkeypatch.setenv('PATH', os.pathsep.join([str(inside.parent), str(outside.parent)]))
    assert shadowing_program('kubectl', windows=False) == str(inside)
    # The same directory reached through a symlink is compared by its canonical path.
    (tmp_path / 'alias').symlink_to(work, target_is_directory=True)
    aliased = tmp_path / 'alias' / 'bin'
    monkeypatch.setenv('PATH', os.pathsep.join([str(aliased), str(outside.parent)]))
    assert shadowing_program('kubectl', windows=False) == str(aliased / 'kubectl')
    # An installed `kubectl` outside the working directory, found first, is what runs.
    monkeypatch.setenv('PATH', os.pathsep.join([str(outside.parent), str(inside.parent)]))
    assert shadowing_program('kubectl', windows=False) is None


@pytest.mark.skipif(os.name == 'nt', reason='POSIX `execvp` semantics')
def test_shadowing_program_is_none_when_the_absolute_entry_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No shadow when the absolute entry comes first, when the relative entry has no match, or when nothing has it.

    Not a VCR test: program lookup reads local `PATH` and files, with no model request.
    """
    work = tmp_path / 'work'
    absolute = _make_kubectl(tmp_path / 'bin')
    (work / 'rel').mkdir(parents=True)
    monkeypatch.chdir(work)
    # The absolute entry resolves `kubectl` before the later relative entry does.
    monkeypatch.setenv('PATH', os.pathsep.join([str(absolute.parent), 'rel']))
    assert shadowing_program('kubectl', windows=False) is None
    # A relative entry ahead of the absolute one but without `kubectl` doesn't shadow it.
    monkeypatch.setenv('PATH', os.pathsep.join(['rel', str(absolute.parent)]))
    assert shadowing_program('kubectl', windows=False) is None
    # No `kubectl` anywhere on `PATH`.
    monkeypatch.setenv('PATH', 'rel')
    assert shadowing_program('kubectl', windows=False) is None
    # Windows finds a bare name in the working directory first, which `working_directory_program` refuses.
    _make_kubectl(work / 'rel' / 'win')
    monkeypatch.setenv('PATH', os.pathsep.join([os.path.join('rel', 'win'), str(absolute.parent)]))
    assert shadowing_program('kubectl', windows=False) == os.path.join('rel', 'win', 'kubectl')
    assert shadowing_program('kubectl', windows=True) is None


@pytest.mark.skipif(os.name == 'nt', reason='requires creating a directory symlink without special privileges')
def test_windows_git_ignores_aliases_of_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'git.exe').touch()
    alias = tmp_path / 'alias'
    alias.symlink_to(workspace, target_is_directory=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', str(alias))
    with pytest.raises(FileNotFoundError):
        git_executable(windows=True)
