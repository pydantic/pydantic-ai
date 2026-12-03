"""Finding the programs Pax starts, and process-tree cleanup shared by shell commands and plugin installation."""

import asyncio
import ntpath
import os
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path


def taskkill_path() -> str:
    """Resolve `taskkill.exe` in the system directory, never through the working directory."""
    return ntpath.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'taskkill.exe')


DEFAULT_PATHEXT = '.COM;.EXE;.BAT;.CMD;.VBS;.JS;.WS;.MSC'
"""The extensions `shutil.which` tries on Windows when `PATHEXT` is unset."""


def windows_program(name: str, *, pathext: bool = False) -> str | None:
    """The first file for `name` in an absolute `PATH` directory but the working directory.

    Windows looks for a bare program name in the working directory before `PATH`, and so does `shutil.which`, so a
    repository could supply its own. Like Windows, it appends only `.exe` to a name without an extension, so a batch
    file is found only by its full name, such as `fmt.cmd`. With `pathext`, it tries each `PATHEXT` extension in
    turn instead, as `shutil.which` does, unless `name` already ends in one.
    """
    files = _program_files(name, pathext=pathext)
    candidates = (directory / file for directory in _search_directories() for file in files)
    return next((str(candidate) for candidate in candidates if candidate.is_file()), None)


def _program_files(name: str, *, pathext: bool) -> list[str]:
    """The file names `windows_program` looks for in each directory, in order."""
    if not pathext:
        return [name if ntpath.splitext(name)[1] else f'{name}.exe']
    extensions = tuple(ext.lower() for ext in (os.environ.get('PATHEXT') or DEFAULT_PATHEXT).split(';') if ext)
    return [name] if name.lower().endswith(extensions) else [name + ext for ext in extensions]


def _search_directories() -> Iterator[Path]:
    """The absolute `PATH` directories, resolved, but the working directory."""
    current = Path.cwd().resolve()
    for directory in os.get_exec_path():
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            continue
        path = path.resolve()
        if path != current:
            yield path


def program_executable(program: str, *, pathext: bool = False, windows: bool = os.name == 'nt') -> str:
    """How to start `program`: a bare name from `windows_program` on Windows; a path, or any program elsewhere, as written.

    Raises `FileNotFoundError`, as starting a missing program does, when Windows has none.
    """
    if not windows or ntpath.dirname(program):
        return program
    if (executable := windows_program(program, pathext=pathext)) is None:
        raise FileNotFoundError(f'{program} was not found in an absolute PATH directory outside the working directory.')
    return executable


def git_executable(*, windows: bool = os.name == 'nt') -> str:
    """How to start Git: `git` on POSIX, whose `PATH` lookup is kept; `git.exe` from `windows_program` on Windows.

    Raises `FileNotFoundError`, as starting a missing `git` does, when Windows has none.
    """
    if not windows:
        return 'git'
    if (executable := windows_program('git')) is None:
        raise FileNotFoundError('git.exe was not found in an absolute PATH directory outside the working directory.')
    return executable


def signal_process_group(pid: int, signum: int) -> None:
    """Signal the process group, including descendants that have not left it."""
    with suppress(ProcessLookupError):
        os.killpg(pid, signum)


async def kill_process_tree(process: asyncio.subprocess.Process | asyncio.SubprocessTransport) -> None:
    """Kill the process and its descendants; the caller must reap it afterwards."""
    pid = process.pid if isinstance(process, asyncio.subprocess.Process) else process.get_pid()
    if sys.platform == 'win32':
        try:
            killer = await asyncio.create_subprocess_exec(
                taskkill_path(),
                '/PID',
                str(pid),
                '/T',
                '/F',
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            await killer.wait()
        except OSError:
            killer_succeeded = False
        else:
            killer_succeeded = killer.returncode == 0
        if not killer_succeeded:
            with suppress(ProcessLookupError):
                process.kill()
    else:
        # Descendants that left the session with `setsid()` detached on purpose, as under any shell.
        signal_process_group(pid, signal.SIGKILL)
