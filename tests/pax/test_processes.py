"""Native executable selection and platform-specific process-tree cleanup."""

import asyncio
import os
import signal
import subprocess
from pathlib import Path
from typing import Literal

import pytest

from pydantic_ai_pax.runtime import processes
from pydantic_ai_pax.runtime.processes import kill_process_tree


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


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_windows_native_executable_uses_absolute_path_directories(
    program: Literal['git', 'gh'], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not tmp_path.resolve().is_relative_to(Path(__file__).resolve().parents[2])
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'relative').mkdir()
    trusted = tmp_path / 'installed tools'
    trusted.mkdir()
    later = tmp_path / 'later'
    later.mkdir()
    empty = tmp_path / 'empty'
    empty.mkdir()
    not_directory = tmp_path / 'file'
    not_directory.touch()
    monkeypatch.chdir(workspace)
    monkeypatch.setenv(
        'PATH',
        os.pathsep.join(
            ('', '.', str(workspace), 'relative', str(not_directory), str(empty), str(trusted), str(later))
        ),
    )
    for directory in (trusted, later):
        assert not directory.resolve().is_relative_to(workspace.resolve())
        (directory / f'{program}.exe').touch()
    # Keep the workspace inert while modeling candidates that must be rejected.
    candidates: set[Path] = {workspace / f'{program}.exe', workspace / 'relative' / f'{program}.exe'}
    is_file = Path.is_file

    def is_candidate(path: Path) -> bool:
        return path in candidates or is_file(path)

    monkeypatch.setattr(Path, 'is_file', is_candidate)
    assert all(path.is_file() for path in candidates)
    assert processes.native_executable(program, windows=True) == str(trusted / f'{program}.exe')


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_windows_native_executable_requires_an_allowed_path(
    program: Literal['git', 'gh'], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PATH', os.pathsep.join(('', '.', str(tmp_path), 'relative')))
    with pytest.raises(FileNotFoundError, match=f'{program}.exe was not found'):
        processes.native_executable(program, windows=True)


@pytest.mark.skipif(os.name == 'nt', reason='directory symlinks require privileges on Windows')
def test_windows_native_executable_excludes_directory_aliases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    alias = tmp_path / 'alias'
    alias.symlink_to(workspace, target_is_directory=True)
    monkeypatch.chdir(workspace)
    monkeypatch.setenv('PATH', str(alias))
    # Model both spellings so an unresolved alias cannot appear to be missing.
    candidates: set[Path] = {workspace / 'git.exe', alias / 'git.exe'}
    is_file = Path.is_file

    def is_candidate(path: Path) -> bool:
        return path in candidates or is_file(path)

    monkeypatch.setattr(Path, 'is_file', is_candidate)
    assert all(path.is_file() for path in candidates)
    assert not (tmp_path / 'missing.exe').is_file()
    with pytest.raises(FileNotFoundError):
        processes.native_executable('git', windows=True)


@pytest.mark.parametrize('program', ['git', 'gh'])
def test_posix_native_executable_preserves_path_lookup(program: Literal['git', 'gh']) -> None:
    assert processes.native_executable(program, windows=False) == program
