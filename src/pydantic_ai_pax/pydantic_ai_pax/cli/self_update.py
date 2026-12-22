"""`/update`: find a newer Pax on the chosen channel and reinstall the `uv tool` environment with it.

`stable` follows PyPI releases. `main` follows the `clai2-bleeding` GitHub release, which CI refreshes with
sdists built from each `main` commit that changes Pax or a package it pins. It installs Pax with the harness
and core sdists from the same commit, whose exact dev pins are not on PyPI. Release downloads are not GitHub
API requests, so neither the check nor the install needs `git` or meets the unauthenticated API rate limit. A
source checkout is updated the same way: the install becomes a `uv tool` Pax. Pax then restarts as the new build and resumes the conversation,
serving its web UI again on the same port with the same token when one ran.
The install replaces the environment's files, so it is refused while another `pax` process runs from it; one
started while uv installs is not covered. A `uv tool` environment installed as `pydantic-clai2`, Pax's former name,
gets `pydantic-ai-pax` as a tool of its own instead: that replaces nothing the `clai2` processes running from the
old environment use, and Pax restarts as `pax`; once another `clai2` session has moved, it restarts into that
`pax` without installing.
On Windows, which locks the files of a running program, the install runs in a new PowerShell window after
Pax exits.
"""

import atexit
import os
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cache, partial
from importlib import metadata
from pathlib import Path
from typing import IO, TYPE_CHECKING, Annotated

from anyio import CancelScope, open_process, run_process, to_thread
from pydantic import StringConstraints, TypeAdapter
from typing_extensions import TypedDict

from pydantic_ai import _version_check
from pydantic_ai_pax.cli.install import (
    COMMAND,
    DISTRIBUTION,
    LEGACY_DISTRIBUTION,
    RECEIPT,
    command_name,
    tool_distribution,
    tool_extras,
    with_extras,
)
from pydantic_ai_pax.config import UpdateChannel
from pydantic_ai_pax.plugins import InstallProgress, UpdateStage
from pydantic_ai_pax.ui.stderr_relay import terminal_stderr

if TYPE_CHECKING:
    import httpx
    from packaging.requirements import Requirement

PACKAGES = (
    'pydantic-ai-pax',
    'pydantic-clai2',
    'pydantic-ai-harness[coder,skills]',
    'pydantic-ai-slim[anthropic,google,mcp,openai]',
    'pydantic-graph',
)
"""Requirements installed together from one commit's sdists; `scripts/build_bleeding.sh` builds the same list."""
BLEEDING_URL = 'https://github.com/pydantic/pydantic-ai/releases/download/clai2-bleeding'
"""The release the `pax-bleeding` workflow publishes: one sdist per package and the manifest."""
BLEEDING_URL_VARIABLE = 'PAX_BLEEDING_URL'
"""Points `main` at another copy of the release, such as a fork's or a local folder served over HTTP."""
_LEGACY_BLEEDING_URL_VARIABLE = 'CLAI_BLEEDING_URL'
"""Fallback variable for `BLEEDING_URL_VARIABLE`."""
MANIFEST = 'clai2-bleeding.json'
"""Names the commit the release's sdists were built from."""
_COMMIT_ARCHIVE = re.compile(r'.*[/-]([0-9a-f]{40})\.tar\.gz')
"""A `main` sdist, or the commit archive earlier builds installed: the full commit ends the file name."""
PYPI_URL = 'https://pypi.org/pypi/pydantic-ai-pax/json'
"""Where `stable` looks: every install, and the update status whenever the version check doesn't answer."""
TIMEOUT = 10.0
"""Seconds a release lookup may take."""


class _VcsInfo(TypedDict):
    commit_id: str


class _DirectURL(TypedDict, total=False):
    url: str
    vcs_info: _VcsInfo


class _ProjectInfo(TypedDict):
    version: str


class _PyPIProject(TypedDict):
    info: _ProjectInfo


_Version = Annotated[str, StringConstraints(pattern=r'^\d+(\.\d+)*$')]
"""A final release, the only text from the endpoint the status row prints; anything else falls back to PyPI."""


class _Release(TypedDict):
    latest: _Version


class _Registries(TypedDict):
    pypi: dict[str, object]
    """Only Pax's entry is read, so another package's never keeps Pax from its answer."""


class _Manifest(TypedDict):
    commit: Annotated[str, StringConstraints(pattern=r'^[0-9a-f]{40}$')]


_DIRECT_URL = TypeAdapter(_DirectURL)
_PYPI_PROJECT = TypeAdapter(_PyPIProject)
_REGISTRIES = TypeAdapter(_Registries)
_RELEASE = TypeAdapter(_Release)
_MANIFEST = TypeAdapter(_Manifest)


def bleeding_url(*, environ: Mapping[str, str] = os.environ) -> str:
    """The `clai2-bleeding` release's download folder: `PAX_BLEEDING_URL` (or `CLAI_BLEEDING_URL`), else Pax's own release."""
    return (
        environ.get(BLEEDING_URL_VARIABLE, '').rstrip('/')
        or environ.get(_LEGACY_BLEEDING_URL_VARIABLE, '').rstrip('/')
        or BLEEDING_URL
    )


@dataclass(frozen=True, kw_only=True)
class Installed:
    """The running Pax: its version, the commit it was built from, whether `uv tool` owns it, and its extras."""

    version: str
    commit: str | None = None
    tool: bool = False
    extras: tuple[str, ...] = ()
    """The extras `uv tool install` installed Pax with, such as `groq`, which an update installs again."""

    @property
    def label(self) -> str:
        """The short commit for a `main` install, otherwise the version."""
        return self.version if self.commit is None else self.commit[:9]


def installed() -> Installed:
    """Read the running distribution's metadata; `uv tool install` leaves a receipt in the environment.

    The commit comes from a `main` sdist or archive URL, or from a `git+` install made by hand.
    """
    return _installed(metadata.distribution(DISTRIBUTION), Path(sys.prefix))


def _installed(distribution: metadata.Distribution, prefix: Path) -> Installed:
    text = distribution.read_text('direct_url.json')
    direct_url = _DIRECT_URL.validate_json(text) if text else _DirectURL()
    archive = _COMMIT_ARCHIVE.fullmatch(direct_url.get('url', ''))
    vcs = direct_url.get('vcs_info')
    return Installed(
        version=distribution.version,
        commit=archive[1] if archive else None if vcs is None else vcs['commit_id'],
        tool=(prefix / RECEIPT).is_file(),
        extras=tool_extras(prefix),
    )


@cache
def running() -> Installed:
    """The build this process runs, read once: another process's `uv tool install` can replace the files later.

    Each web UI session builds its own shell and `Updates`, so reading `installed()` there would take a newer
    install's metadata for the code still in memory.
    """
    return installed()


def _runs(current: Installed, channel: UpdateChannel, target: str) -> bool:
    """Whether `current` is `target`: its commit on `main`; on `stable`, its version, from a release, not Git."""
    return current.commit == target if channel == 'main' else current.commit is None and current.version == target


def latest(channel: UpdateChannel, *, transport: 'httpx.BaseTransport | None' = None) -> str:
    """The newest PyPI version for `stable`, or the commit the `clai2-bleeding` release was built from for `main`."""
    import httpx

    with httpx.Client(transport=transport, timeout=TIMEOUT, follow_redirects=True) as client:
        if channel == 'stable':
            response = client.get(PYPI_URL).raise_for_status()
            return _PYPI_PROJECT.validate_json(response.content)['info']['version']
        response = client.get(f'{bleeding_url()}/{MANIFEST}').raise_for_status()
    return _MANIFEST.validate_json(response.content)['commit']


def checked_latest(*, transport: 'httpx.BaseTransport | None' = None) -> str | None:
    """The newest Pax release from Pydantic AI's version check, or `None` when PyPI should answer instead.

    The check keeps the library's limits: only once a banner has announced it, and at most once per 24 hours
    shared with the banner, see https://pydantic.dev/docs/ai/production/network-requests/. Every other lookup,
    and any that fails, goes to PyPI.
    """
    import httpx

    if (checked_at := _version_check.claim_due_check()) is None:
        return None
    try:
        with httpx.Client(transport=transport, timeout=TIMEOUT, follow_redirects=True) as client:
            response = client.get(
                _version_check.VERSION_CHECK_URL, headers={'User-Agent': _version_check.user_agent(pax=True)}
            ).raise_for_status()
        body = response.json()
        _version_check.record_response(checked_at, body)
        if (entry := _REGISTRIES.validate_python(body)['pypi'].get(DISTRIBUTION)) is None:
            return None
        return _RELEASE.validate_python(entry)['latest']
    except (httpx.HTTPError, ValueError):
        return None


@dataclass(frozen=True, kw_only=True)
class Update:
    """A newer Pax: a PyPI version for `stable`, a full commit SHA for `main`."""

    channel: UpdateChannel
    target: str
    move: bool = False
    """The running build again, installed only to move a `pydantic-clai2` environment to `pax`."""
    extras: tuple[str, ...] = ()
    """The extras of the running install, kept by the reinstall."""

    @property
    def label(self) -> str:
        """The version, or the commit shortened like `git log --oneline`."""
        return self.target if self.channel == 'stable' else self.target[:9]

    def by_hand(self, command: str) -> str:
        """Why this Pax cannot install it without uv on `PATH`, and the `command` to run instead."""
        if self.move:
            return f'clai2 moves itself to {COMMAND} only when uv is on PATH. To move it by hand, run:\n{command}'
        return (
            f'Pax {self.label} is available on the {self.channel} channel. Pax updates itself only when uv is '
            f'on PATH. To update by hand, run:\n{command}'
        )

    def in_use(self, others: list[str]) -> str:
        """Why this cannot install while the `others` processes run from the install it would replace."""
        action = f'moving to {COMMAND}' if self.move else f'updating to {self.label}'
        return (
            f'Not {action}: other {COMMAND} processes run from the install it would replace, '
            f'and would break (PID {", ".join(others)}). Quit them, then update again.'
        )

    def done(self) -> str:
        """What a successful install did."""
        if self.move:
            return f'Moved clai2 to {COMMAND} {self.label} ({self.channel}).'
        return f'Updated Pax to {self.label} ({self.channel}).'

    def requirement(self, name: str) -> str:
        """`name` from this commit's sdist in the `clai2-bleeding` release, named as `scripts/build_bleeding.sh` names it."""
        stem = name.partition('[')[0].replace('-', '_')
        return f'{name} @ {bleeding_url()}/{stem}-{self.target}.tar.gz'

    def overrides(self) -> str:
        """Install Pax and its pinned packages from one commit, preserving extras that uv overrides replace.

        Each package keeps the extras the install's own extras require of it, as `pydantic-ai-pax[groq]` does
        `pydantic-ai-slim[groq]`, read from the running build's metadata.
        """
        extras = required_extras({DISTRIBUTION: set(self.extras)})
        return ''.join(
            f'{self.requirement(with_extras(name, tuple(sorted(found))))}\n' for name, found in extras.items()
        )

    def command(self, *, uv: str, overrides: Path | None) -> list[str]:
        """The `uv tool install` of `pydantic-ai-pax` that replaces its install; `main` reads `overrides`.

        From a `pydantic-clai2` environment, it installs `pydantic-ai-pax` next to it as its own tool.
        `--compile-bytecode` writes the `.pyc` files during the install, so the restart into the new build
        does not compile every module it imports.
        """
        install = [uv, 'tool', 'install', '--force', '--compile-bytecode']
        distribution = with_extras(DISTRIBUTION, self.extras)
        if self.channel == 'stable':
            return [*install, f'{distribution}=={self.target}']
        assert overrides is not None, 'a main install needs the overrides file'
        return [*install, '--overrides', str(overrides), distribution]


def _requires(name: str, extras: set[str]) -> 'list[Requirement]':
    """What the installed `name` requires with `extras`, or nothing when it is not installed.

    The `pydantic-clai2` shim is installed only in its own environment.
    """
    from packaging.requirements import Requirement

    try:
        requires = metadata.requires(name) or []
    except metadata.PackageNotFoundError:
        return []
    active = {'', *extras}
    return [
        requirement
        for requirement in map(Requirement, requires)
        if requirement.marker is None or any(requirement.marker.evaluate({'extra': extra}) for extra in active)
    ]


def required_extras(requested: Mapping[str, set[str]]) -> dict[str, set[str]]:
    """The extras of each of `PACKAGES` that their own extras and `requested` require, per the running build.

    An override replaces its package's requirements, extras included, so the overrides name them all.
    """
    from packaging.requirements import Requirement

    extras = {(requirement := Requirement(name)).name: set(requirement.extras) for name in PACKAGES}
    for name, found in requested.items():
        extras[name] |= found
    pending = list(extras)
    while pending:
        name = pending.pop()
        for requirement in _requires(name, extras[name]):
            if requirement.name in extras and not requirement.extras <= extras[requirement.name]:
                extras[requirement.name] |= requirement.extras
                pending.append(requirement.name)
    return extras


def find_update(channel: UpdateChannel, current: Installed, target: str) -> Update | None:
    """Offer `target` unless it is what runs; a Git install on `stable` is offered the release.

    A `pydantic-clai2` environment is offered what runs too, as a move to `pax`: its package has no releases
    after the last one that moves it.
    """
    if not _runs(current, channel, target):
        return Update(channel=channel, target=target, extras=current.extras)
    if tool_distribution() != LEGACY_DISTRIBUTION:
        return None
    return Update(channel=channel, target=target, extras=current.extras, move=True)


def find_uv(*, environ: Mapping[str, str] = os.environ, windows: bool = os.name == 'nt') -> str | None:
    """`uv` from the absolute `PATH` entries only.

    Not `shutil.which`: on Windows before Python 3.12 it searches the working directory first, even with
    `path=`, so a repository could supply its own `uv.exe`.
    """
    extensions = environ.get('PATHEXT', '.EXE').split(os.pathsep) if windows else ['']
    for directory in environ.get('PATH', '').split(os.pathsep):
        if not os.path.isabs(directory):
            continue
        for extension in extensions:
            candidate = os.path.join(directory, f'uv{extension}')
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def _powershell_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def powershell(command: Sequence[str]) -> str:
    """The install as one PowerShell line, for Windows."""
    return f'& {" ".join(_powershell_quote(part) for part in command)}'


def after_exit_script(command: Sequence[str], *, pid: int, overrides: Path | None) -> str:
    """A PowerShell script that waits for Pax to exit, installs, removes `overrides`, and keeps its window open.

    Windows refuses to replace files a running program uses, so the install cannot run inside Pax.
    """
    lines = [
        f'Wait-Process -Id {pid} -ErrorAction SilentlyContinue',
        # The `pax.exe` (or legacy `clai2.exe`) launcher exits just after the Python process it started.
        'Start-Sleep -Seconds 1',
        powershell(command),
        '$code = $LASTEXITCODE',
        *([f'Remove-Item -LiteralPath {_powershell_quote(str(overrides))}'] if overrides is not None else []),
        f'if ($code -eq 0) {{ \'Updated Pax. Start {COMMAND} again.\' }} else {{ "uv exited with status $code." }}',
        "Read-Host 'Press Enter to close'",
    ]
    return '\n'.join(lines)


_CREATE_NEW_CONSOLE = 0x10
"""`subprocess.CREATE_NEW_CONSOLE`, which the module defines only on Windows."""


def _start_detached(argv: Sequence[str], env: Mapping[str, str]) -> None:  # pragma: no cover -- Windows only
    subprocess.Popen(argv, creationflags=_CREATE_NEW_CONSOLE, close_fds=True, env=env)


_SCRIPT_VARIABLE = 'PAX_UPDATE_SCRIPT'


def install_after_exit(
    script: str,
    *,
    environ: Mapping[str, str] = os.environ,
    start: Callable[[Sequence[str], Mapping[str, str]], None] = _start_detached,
) -> None:
    """Run `script` in a new console with Windows PowerShell, found by full path rather than a `PATH` search.

    The script reaches PowerShell in an environment variable, which it unsets before running the script, not on
    its command line, where antivirus software flags an `-EncodedCommand` launch.
    """
    root = environ.get('SystemRoot', r'C:\Windows')
    executable = f'{root}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe'
    bootstrap = f'$s = $env:{_SCRIPT_VARIABLE}; Remove-Item Env:{_SCRIPT_VARIABLE}; & ([ScriptBlock]::Create($s))'
    start(
        [executable, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-Command', bootstrap],
        {**environ, _SCRIPT_VARIABLE: script},
    )


@dataclass(frozen=True, kw_only=True)
class WebHandoff:
    """The web UI a Pax served when `/update` restarted it: the new build serves it again, so open pages reconnect."""

    port: int
    token: str


class Relaunch(SystemExit):
    """Raised by `chat` and `run_web` once the shell has closed after `/update`: the CLI starts `executable` in its place.

    A `SystemExit`, so a caller other than the CLI exits as it did before Pax restarted itself.
    """

    def __init__(
        self,
        *,
        executable: str,
        session_id: str | None,
        new_session_id: str | None = None,
        web: WebHandoff | None = None,
        launch_plugins: Sequence[str] = (),
        only_plugins: Collection[str] | None = None,
        workspace: str | None = None,
        model: str | None = None,
    ) -> None:
        """Resume `session_id` when set, or else start the new conversation under `new_session_id`; serve `web` again.

        `launch_plugins` are the `-x` plugins still loaded for the launch, which the new build loads too.
        `only_plugins` are the plugins a `--minimal` launch may load by now, with those enabled or added since, which
        the new build's `--minimal` launch may load too.
        `workspace` is the directory to start in, when the session may have left the one Pax started in.
        `model` replaces the launch's `--model` flag with the model the session switched to, and only when the
        launch passed `--model`.
        """
        super().__init__(0)
        self.executable = executable
        self.session_id = session_id
        self.new_session_id = new_session_id
        self.web = web
        self.launch_plugins = tuple(launch_plugins)
        self.only_plugins = None if only_plugins is None else frozenset(only_plugins)
        self.workspace = workspace
        self.model = model


async def _tool_dir(uv: str, *options: str) -> Path | None:
    result = await run_process([uv, 'tool', 'dir', *options], check=False)
    return Path(result.stdout.decode().strip()) if result.returncode == 0 else None


async def tool_executable(uv: str) -> str | None:
    """The `pax` that `uv tool install` just wrote to uv's tool bin directory, if it is there."""
    directory = await _tool_dir(uv, '--bin')
    path = None if directory is None else directory / COMMAND
    return str(path) if path is not None and await to_thread.run_sync(path.is_file) else None


def _environment_build(environment: Path) -> Installed | None:
    """The Pax installed in the `uv tool` environment `environment`, read from its metadata, not by running it."""
    # `lib/pythonX.Y/site-packages` on POSIX, `Lib/site-packages` on Windows.
    path = [
        str(folder)
        for folder in (*environment.glob('lib/python*/site-packages'), environment / 'Lib' / 'site-packages')
    ]
    found = next(iter(metadata.distributions(name=DISTRIBUTION, path=path)), None)
    return None if found is None else _installed(found, environment)


async def tool_build(uv: str) -> Installed | None:
    """The Pax in the `pydantic-ai-pax` `uv tool` environment, if one is installed; nothing in it runs."""
    directory = await _tool_dir(uv)
    return None if directory is None else await to_thread.run_sync(_environment_build, directory / DISTRIBUTION)


RUNNING = 'clai2-running'
"""The folder in a `uv tool` environment where each `pax` running from it locks a `PID-NAMESPACE-TOKEN.lock` file."""

_PENDING_MAX_AGE = 60.0
"""Seconds after which a `.pending` file is one a process left when it crashed before locking it."""


def _process_prefix() -> str:
    # Containers sharing the environment can reuse a PID; on Linux, their PID namespaces tell them apart.
    namespace = Path('/proc/self/ns/pid')
    return f'{os.getpid()}-{namespace.stat().st_ino if namespace.exists() else 0}-'


def hold_environment(prefix: Path = Path(sys.prefix)) -> IO[bytes] | None:
    """Mark this process as running from the `uv tool` environment at `prefix` while the returned file stays open.

    `None` outside a `uv tool` environment, on Windows (whose install waits for Pax to exit), or where the lock
    cannot be taken. A normal interpreter exit removes the file; after a crash or the `/update` restart's `execv`, the
    kernel releases the lock and `running_elsewhere` removes it.
    """
    if sys.platform == 'win32' or not (prefix / RECEIPT).is_file():
        return None
    import fcntl

    # The token keeps the name of a file left behind before `/update` restarted this process apart.
    pending = prefix / RUNNING / f'{_process_prefix()}{secrets.token_hex(4)}.pending'
    try:
        pending.parent.mkdir(exist_ok=True)
        file = pending.open('wb')
    except OSError:
        return None
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Named `.lock` only once locked, so `running_elsewhere` never takes it for one left behind.
        lock = pending.with_suffix('.lock')
        pending.rename(lock)
    except OSError:
        file.close()
        pending.unlink(missing_ok=True)
        return None
    atexit.register(_release, file, lock)
    return file


def _release(file: IO[bytes], lock: Path) -> None:
    lock.unlink(missing_ok=True)
    file.close()


def running_elsewhere(environment: Path) -> list[str]:
    """The PIDs of the other `pax` processes running from `environment`; removes the files of ones that exited."""
    if sys.platform == 'win32':  # pragma: no cover -- `fcntl` is POSIX only, and Windows installs after Pax exits.
        return []
    import fcntl

    running = environment / RUNNING
    stale = time.time() - _PENDING_MAX_AGE
    for path in running.glob('*.pending'):
        with suppress(OSError):
            if path.stat().st_mtime < stale:
                path.unlink()
    pids: list[str] = []
    own = _process_prefix()
    for path in running.glob('*.lock'):
        if path.name.startswith(own):
            continue
        try:
            with path.open('rb') as file:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path.unlink()
        except BlockingIOError:
            pids.append(path.stem.partition('-')[0])
        except OSError:  # Removed meanwhile by another check.
            continue
    return sorted(pids)


async def sibling_processes(uv: str) -> list[str]:
    """The PIDs of other `pax` processes running from the `uv tool` environment an install would replace.

    That is always the `pydantic-ai-pax` one: the install leaves a `pydantic-clai2` environment, and the `clai2`
    processes running from it, as they are.
    """
    directory = await _tool_dir(uv)
    return [] if directory is None else await to_thread.run_sync(running_elsewhere, directory / DISTRIBUTION)


def moved_notice(session_id: str | None) -> str | None:
    """What an install from a `pydantic-clai2` environment tells the person, resuming `session_id`; `None` elsewhere.

    The old environment stays, so sessions that start `clai2` by name keep working until the person removes it.
    """
    if tool_distribution() != LEGACY_DISTRIBUTION:
        return None
    start = f'clai2 is now {COMMAND}, installed as its own uv tool: start it with {COMMAND} from now on'
    resume = (
        f'{start}, and resume a conversation with {COMMAND} --resume <ID>.'
        if session_id is None
        else f'{start}. This conversation continues in it; to reopen it later, run {COMMAND} --resume {session_id}.'
    )
    return (
        f'{resume} clai2 keeps working until you remove it: once no session uses it, '
        f'run uv tool uninstall {LEGACY_DISTRIBUTION}.'
    )


def _in_thread(work: Callable[[], None]) -> None:
    threading.Thread(target=work, name='pax-update-check', daemon=True).start()


Output = Callable[[str], Awaitable[None]]
"""Receives each line uv prints."""


async def _run_uv(command: Sequence[str], output: Output | None = None) -> int:
    if output is None:
        # Use the terminal so uv's progress shows; slash commands run with the editor suspended.
        result = await run_process(command, stdout=None, stderr=terminal_stderr(), check=False)
        return result.returncode
    # A plugin shows the install too, such as the web UI: read uv's lines, and still print them here.
    async with await open_process(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        assert process.stdout is not None, 'piped above'
        pending = b''
        async for chunk in process.stdout:
            *lines, pending = (pending + chunk).split(b'\n')
            for line in lines:
                await _print_line(line, output)
        if pending:
            await _print_line(pending, output)
    assert process.returncode is not None, 'the process exited with its context'
    return process.returncode


async def _print_line(line: bytes, output: Output) -> None:
    text = line.decode(errors='replace').rstrip('\r')
    # Straight to the terminal, as uv would have written it, before the editor comes back.
    terminal = terminal_stderr()
    os.write(2 if terminal is None else terminal, f'{text}\n'.encode())
    await output(text)


def _write_overrides(text: str) -> Path:
    # A private file, not a fixed name in a shared temporary folder another user could plant first.
    descriptor, name = tempfile.mkstemp(prefix='pax-overrides-', suffix='.txt')
    with os.fdopen(descriptor, 'w', encoding='utf-8') as file:
        file.write(text)
    return Path(name)


CHECK_MAX_AGE = 3600.0
"""Seconds before the footer checks for a newer Pax again."""


@dataclass(frozen=True, kw_only=True)
class UpdateCheck:
    """What a check of `channel` found: a newer Pax in `update`, none, or the `error` that kept it from telling."""

    channel: UpdateChannel
    update: Update | None = None
    error: str | None = None
    checked: float = field(default=0.0, compare=False)
    """When the answer landed, on `Updates.clock`."""


@dataclass(kw_only=True)
class Updates:
    """The footer's update notice, the update menu's status, and the `/update` install, for the channel the settings name."""

    channel: Callable[[], UpdateChannel]
    current: Installed = field(default_factory=installed)
    fetch: Callable[[UpdateChannel], str] = latest
    checked: Callable[[], str | None] = checked_latest
    """The day's version check, which only `check` uses, for a `uv tool` install: `/update` installs what `fetch` finds."""
    spawn: Callable[[Callable[[], None]], None] = _in_thread
    """Runs the background check; tests run it inline."""
    clock: Callable[[], float] = time.monotonic
    """Times the check's answers, to check again once they are old."""
    run: Callable[[Sequence[str], Output | None], Awaitable[int]] = _run_uv
    """Runs uv, handing its lines to the output when there is one."""
    report: Callable[[], Callable[[InstallProgress], Awaitable[None]] | None] = lambda: None
    """Who hears how an install goes: the shell's plugins, while one listens."""
    capture: Callable[[], bool] = lambda: False
    """Whether to read uv's lines for `report`, which turns uv's progress bars into plain lines: only for a page."""
    serving: Callable[[], WebHandoff | None] = lambda: None
    """The web UI served now, for the new `pax` to serve again once `/update` restarts Pax."""
    find_uv: Callable[[], str | None] = find_uv
    windows: bool = os.name == 'nt'
    hand_off: Callable[[str], None] = install_after_exit
    """Starts the Windows install that runs after Pax exits."""
    locate: Callable[[str], Awaitable[str | None]] = tool_executable
    """Finds the installed `pax` from the uv executable."""
    others: Callable[[str], Awaitable[list[str]]] = sibling_processes
    """Finds the other `pax` processes the install would break, from the uv executable."""
    on_disk: Callable[[], Installed] = installed
    """Reads the install again: another process's `uv tool install` can replace it under this one."""
    resume: Callable[[], str | None] = lambda: None
    """The saved conversation to resume once Pax starts again, for a refusal that asks for a restart."""
    tool: Callable[[str], Awaitable[Installed | None]] = tool_build
    """Reads the Pax a `uv tool` environment of its own holds, from the uv executable."""
    restart_required: bool = False
    """Set after a successful install: the running environment was replaced, so the shell exits."""
    relaunch: str | None = None
    """The new `pax` to start once the shell has exited, when the install found one."""
    failed: bool = False
    """Set when an update was found but not installed: uv failed, is not on `PATH`, or other `pax`s run from it."""
    web: WebHandoff | None = None
    """The web UI for the new `pax` to serve again, read before uv replaced the installed code."""
    _checked: UpdateChannel | None = field(default=None, init=False)
    _result: UpdateCheck | None = field(default=None, init=False)
    _done: threading.Event = field(default_factory=threading.Event, init=False)
    _started: float = field(default=0.0, init=False)

    async def _in_use(self, uv: str | None, update: Update) -> str | None:
        """Why `update` cannot replace the install now: other `pax` processes run from it and would break."""
        if uv is None or self.windows or not (others := await self.others(uv)):
            return None
        self.failed = True
        return update.in_use(others)

    async def _instead_of_installing(self, uv: str | None, update: Update) -> str | None:
        """What `command` says when it does not install `update` now; `None` to go on and install it.

        A `clai2` restarts into the `pax` another session moved to, whether or not its own build is the newest;
        other `pax` processes refuse an install. On Windows the install runs after exit, as every update there does.
        """
        legacy = tool_distribution() == LEGACY_DISTRIBUTION
        if legacy and uv is not None and not self.windows and await self._moved_already(uv, update):
            return await self._restart_into_moved(uv, update)
        return await self._in_use(uv, update)

    async def _moved_already(self, uv: str, update: Update) -> bool:
        """Whether another `clai2` session already installed the `pax` that `update` moves to."""
        moved = await self.tool(uv)
        return (
            moved is not None
            and _runs(moved, update.channel, update.target)
            and set(update.extras) <= set(moved.extras)
        )

    async def _restart_into_moved(self, uv: str, update: Update) -> str:
        """Restart into the `pax` another `clai2` session moved to, as the move would after installing it.

        Installing it again would replace the environment that `pax` runs from, which is refused while it runs.
        """
        self.restart_required = True
        self.relaunch = await self.locate(uv)
        self.web = self.serving() if self.relaunch is not None else None
        if (report := self.report()) is not None:
            stage: UpdateStage = 'installed' if self.relaunch is None else 'restarting'
            await report(InstallProgress(stage=stage, target=update.label))
        done = f'{COMMAND} {update.label} ({update.channel}) is installed already.'
        if self.relaunch is None:
            return _with_notice(f'{done} Exiting; start {COMMAND} to use it.')
        return f'{done} Restarting...'

    async def _refusal(self, args: list[str]) -> str | None:
        """Why this process cannot update at all: another one replaced its `uv tool` install since it started.

        The new files are not the code it runs, so `/update` would import modules it does not match.
        Raises `ValueError` for arguments `/update` does not take.
        """
        if args not in ([], ['now']):
            raise ValueError(
                'Usage: /update opens the update menu; /update now installs the newest Pax. '
                'Pick the channel with /set updates.channel stable|main.'
            )
        if not self.current.tool or (now := await to_thread.run_sync(self.on_disk)) == self.current:
            return None
        self.failed = True
        again = f'{command_name()} --resume {session}' if (session := self.resume()) else command_name()
        return (
            f'Not updating: another process installed Pax {now.label} in place of the {self.current.label} this '
            f'one runs, so this one cannot update or restart itself. Quit, then run {again} to use it.'
        )

    def segment(self) -> str:
        """A status-row hint once a background check finds an update; checks again on a channel change or after an hour.

        Only `uv tool` installs check, so a source checkout never contacts PyPI or GitHub on its own; neither does
        any install with `PYDANTIC_AI_NO_VERSION_CHECK` or `DO_NOT_TRACK` set. `/update` still looks when asked.
        """
        if not self.current.tool or not _version_check.version_check_enabled():
            return ''
        found = self.check()
        if found is None or found.update is None:
            return ''
        return f'move to {COMMAND}: /update' if found.update.move else f'update {found.update.label}: /update'

    def check(self, *, wait: float = 0.0, max_age: float = CHECK_MAX_AGE) -> UpdateCheck | None:
        """The check of the current channel, started in the background unless one ran for it within `max_age` seconds.

        `None` while the channel's first check runs; an older answer stays until a newer one lands. Waits for the
        answer until `wait` seconds after the check started, so a menu opened at once can show it.
        """
        channel = self.channel()
        stale = self._result is not None and self.clock() - self._result.checked > max_age
        if channel != self._checked or (self._done.is_set() and stale):
            if channel != self._checked:
                self._result = None
            done = threading.Event()
            self._checked, self._done, self._started = channel, done, time.monotonic()
            self.spawn(lambda: self._check(channel, done))
        if (left := self._started + wait - time.monotonic()) > 0:
            self._done.wait(left)
        found = self._result
        return found if found is not None and found.channel == channel else None

    def _check(self, channel: UpdateChannel, done: threading.Event) -> None:
        import httpx
        from packaging.version import Version

        try:
            # Just after a release the endpoint can lag PyPI; an answer no newer than what runs asks PyPI too.
            version = self.checked() if channel == 'stable' and self.current.tool else None
            if version is None or Version(version) <= Version(self.current.version):
                version = self.fetch(channel)
            update = find_update(channel, self.current, version)
            found = UpdateCheck(channel=channel, update=update, checked=self.clock())
        except (httpx.HTTPError, ValueError) as exc:
            # Offline or rate-limited: no footer notice. The menu says why, and `/update now` reports it too.
            error = str(exc).partition('\n')[0] or type(exc).__name__
            found = UpdateCheck(channel=channel, error=error, checked=self.clock())
        if channel == self._checked:  # Not a check of a channel the settings have since left.
            self._result = found
        done.set()

    async def command(self, args: list[str]) -> str:
        """Install the newest Pax on the current channel with `uv tool install`, then restart into it.

        `/update now` in a session, where bare `/update` opens the menu; `pax --update` passes no arguments.
        """
        if (refusal := await self._refusal(args)) is not None:
            return refusal
        channel = self.channel()
        update = find_update(channel, self.current, await to_thread.run_sync(self.fetch, channel))
        if update is None:
            return f'Pax {self.current.label} is the newest on the {channel} channel.'
        uv = await to_thread.run_sync(self.find_uv)
        if (instead := await self._instead_of_installing(uv, update)) is not None:
            return instead
        # `overrides` reads the installed packages' metadata, off the event loop too.
        overrides = (
            await to_thread.run_sync(lambda: _write_overrides(update.overrides())) if channel == 'main' else None
        )
        command = update.command(uv=uv or 'uv', overrides=overrides)
        if uv is None:
            self.failed = True
            # Keep the overrides file: the printed command reads it.
            shown = powershell(command) if self.windows else shlex.join(command)
            return update.by_hand(shown)
        if self.windows:
            await self._hand_off(command, overrides)
            self.restart_required = True
            return _with_notice(
                f'Installing Pax {update.label} ({channel}) in a new window once Pax exits. '
                f'Exiting; start {COMMAND} again when it finishes.'
            )
        report = self.report()

        async def tell(stage: UpdateStage, text: str = '') -> None:
            if report is not None:
                await report(InstallProgress(stage=stage, target=update.label, text=text))

        async def line(text: str) -> None:
            await tell('output', text)

        # Cancelling uv halfway could leave the environment half replaced, so let it finish.
        code: int | None = None
        try:
            # Read now: once uv has run, a module imported for the first time is the new build's, which may need
            # names the old build's modules already in memory lack.
            served = self.serving()
            with CancelScope(shield=True):
                await tell('installing')
                code = await self.run(command, line if report is not None and self.capture() else None)
        finally:
            await _remove(overrides)
            if code != 0:  # Also when uv could not run at all.
                await tell('failed')
        if code != 0:
            self.failed = True
            return f'uv exited with status {code}; see its output above.'
        self.restart_required = True
        self.relaunch = await self.locate(uv)
        self.web = served if self.relaunch is not None else None
        await tell('installed' if self.relaunch is None else 'restarting')
        done = update.done()
        if self.relaunch is None:
            return _with_notice(f'{done} Exiting; start {COMMAND} again to use it.')
        # The CLI tells the person about the move to `pax` as it restarts, once it knows the conversation to resume.
        return f'{done} Restarting...'

    async def _hand_off(self, command: Sequence[str], overrides: Path | None) -> None:
        try:
            # The script removes the overrides file once uv has read it.
            self.hand_off(after_exit_script(command, pid=os.getpid(), overrides=overrides))
        except BaseException:
            await _remove(overrides)
            raise


async def _remove(overrides: Path | None) -> None:
    if overrides is not None:
        with CancelScope(shield=True):
            await to_thread.run_sync(partial(overrides.unlink, missing_ok=True))


def _with_notice(result: str) -> str:
    """`result`, then the move to `pax` when there is one, for an install that does not restart into it."""
    notice = moved_notice(None)
    return result if notice is None else f'{result}\n{notice}'
