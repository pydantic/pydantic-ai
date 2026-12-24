"""Finding the programs Pax starts, and process-tree cleanup shared by shell commands and plugin installation."""

import asyncio
import ntpath
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path


def absolute_program(
    name: str, *, environ: Mapping[str, str] = os.environ, windows: bool = os.name == 'nt'
) -> str | None:
    """The executable `name` in an absolute `PATH` directory, else `None`.

    Relative and empty `PATH` entries are skipped, so a program in the working directory is not
    picked up through an entry such as `.`. On Windows, each `PATHEXT` extension is tried in turn.
    """
    extensions = environ.get('PATHEXT', '.EXE').split(os.pathsep) if windows else ['']
    for directory in environ.get('PATH', '').split(os.pathsep):
        if not os.path.isabs(directory):
            continue
        for extension in extensions:
            candidate = os.path.join(directory, f'{name}{extension}')
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def shadowing_program(
    name: str, *, environ: Mapping[str, str] = os.environ, windows: bool = os.name == 'nt'
) -> str | None:
    """The executable a `PATH` entry the working directory controls would run for `name` first, else `None`.

    POSIX `execvp` searches every `PATH` entry in order, so the first entry holding `name` is what the OS runs. When
    that entry is relative or empty, such as `.`, or absolute but inside the working directory (compared as
    canonical paths, as the harness bubblewrap launcher compares them), a file planted there would run instead of an
    installed program. This returns it, so a caller that starts `name` by bare name can refuse instead. On Windows a
    bare name is found in the working directory first, which `working_directory_program` already refuses, so this
    returns `None` there.
    """
    if windows:
        return None
    working_dir = os.path.realpath(os.curdir)
    for directory in environ.get('PATH', '').split(os.pathsep):
        candidate = os.path.join(directory or os.curdir, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate if _working_directory_controls(directory, working_dir) else None
    return None


def _working_directory_controls(directory: str, working_dir: str) -> bool:
    """Whether the `PATH` entry `directory` is relative or empty, or inside the canonical `working_dir`."""
    if not os.path.isabs(directory):
        return True
    return os.path.commonpath([os.path.realpath(directory), working_dir]) == working_dir


def taskkill_path() -> str:
    """Resolve `taskkill.exe` in the system directory, never through the working directory."""
    return ntpath.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'taskkill.exe')


def windows_program(name: str, *, pathext: bool = False) -> str | None:
    """The first file for `name` in an absolute `PATH` directory but the working directory.

    Windows looks for a bare program name in the working directory before `PATH`, and so does `shutil.which`, so a
    repository could supply its own. Like Windows, it appends only `.exe` to a name without an extension, so a batch
    file is found only by its full name, such as `fmt.cmd`. With `pathext`, it tries each `PATHEXT` extension in
    turn instead, as `shutil.which` does, unless `name` already ends in one.
    """
    files = _program_files(name, pathext=pathext)
    current = Path.cwd().resolve()
    for directory in os.get_exec_path():
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            continue
        path = path.resolve()
        if path == current:
            continue
        for file in files:
            if (path / file).is_file():
                return str(path / file)
    return None


def _program_files(name: str, *, pathext: bool) -> list[str]:
    """The file names to look for in one directory for the program `name`, in order."""
    if not pathext:
        return [name if ntpath.splitext(name)[1] else f'{name}.exe']
    # What `shutil.which` assumes when `PATHEXT` is unset.
    pathexts = os.environ.get('PATHEXT') or '.COM;.EXE;.BAT;.CMD;.VBS;.JS;.WS;.MSC'
    extensions = tuple(ext.lower() for ext in pathexts.split(';') if ext)
    return [name] if name.lower().endswith(extensions) else [name + ext for ext in extensions]


def bare_program_name(program: str) -> str | None:
    """`program` without its drive when that names no folder, else `None`.

    A drive alone, as in `C:firefox`, is no folder: Windows reads such a name from that drive's working directory.
    """
    name = ntpath.splitdrive(program)[1]
    return None if ntpath.dirname(name) else name


def program_executable(program: str, *, pathext: bool = False, windows: bool = os.name == 'nt') -> str:
    """How to start `program`: on Windows, a bare name from `windows_program`; otherwise `program` as written.

    A program written with a folder, and any program on POSIX, is returned unchanged. The name after a drive alone, as
    in `C:firefox`, is looked up. Raises `FileNotFoundError`, as starting a missing program does, when Windows has none.
    """
    name = bare_program_name(program)
    if not windows or name is None:
        return program
    if (executable := windows_program(name, pathext=pathext)) is None:
        raise FileNotFoundError(
            f'`{program}` was not found in an absolute PATH directory outside the working directory.'
        )
    return executable


def working_directory_program(name: str) -> str | None:
    """The file Windows would start from the process's working directory for the bare program `name`, if it is there.

    For a program an SDK starts by name, taking no path to it, so Pax can refuse instead. As Windows does, a name
    without an extension gets `.exe`.
    """
    filename = _program_files(name, pathext=False)[0]
    return filename if Path(filename).is_file() else None


def git_executable(*, windows: bool = os.name == 'nt') -> str:
    """How to start Git: `git` on POSIX, whose `PATH` lookup is kept; `git.exe` from `windows_program` on Windows.

    Raises `FileNotFoundError`, as starting a missing `git` does, when Windows has none.
    """
    return program_executable('git', windows=windows)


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
