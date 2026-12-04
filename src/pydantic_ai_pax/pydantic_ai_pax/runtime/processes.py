"""Finding the programs Pax starts, and process-tree cleanup shared by shell commands and plugin installation."""

import asyncio
import ntpath
import os
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path


def taskkill_path() -> str:
    """Resolve `taskkill.exe` in the system directory, never through the working directory."""
    return ntpath.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'taskkill.exe')


def windows_program(name: str) -> str | None:
    """`NAME.exe` from the first absolute `PATH` directory other than the working directory that has it.

    Windows looks for a bare program name in the working directory before `PATH`, and so does `shutil.which`, so a
    repository could supply its own. Like Windows, it looks only for `.exe`.
    """
    current = Path.cwd().resolve()
    for directory in os.get_exec_path():
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            continue
        path = path.resolve()
        if path == current:
            continue
        executable = path / f'{name}.exe'
        if executable.is_file():
            return str(executable)
    return None


def working_directory_program(name: str) -> str | None:
    """The file Windows would start from the process's working directory for the bare program `name`, if it is there.

    For a program an SDK starts by name, taking no path to it, so Pax can refuse instead. As Windows does, a name
    without an extension gets `.exe`.
    """
    filename = name if ntpath.splitext(name)[1] else f'{name}.exe'
    return filename if Path(filename).is_file() else None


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
