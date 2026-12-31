"""A [workspace backend][pydantic_ai.workspaces.WorkspaceBackend] in a local Docker (or Podman) container.

CLI behavior verified 2026-10-21 against Docker 29.2 (runc, in Colima) and Podman 6.1.4 (crun, in a Podman
machine) on macOS, see https://docs.docker.com/reference/cli/docker/ and
https://docs.podman.io/en/latest/Commands.html. Re-check these before changing how containers are created,
commands run or stopped, or errors read, by running
`PYDANTIC_AI_HARNESS_DOCKER_LIVE=1 DOCKER_REQUIRE_LIVE=1 pytest -m docker_live tests/harness/docker_container` once
as is and once with `PYDANTIC_AI_HARNESS_DOCKER_EXECUTABLE=podman`:

- `docker run --workdir` creates a missing directory; `podman run --workdir` refuses it.
- Killing the local `docker exec` client leaves its command running in the container.
- A `docker exec` process leads a session of its own, so its process group is the command's. Under crun 1.14.1
  (Podman 4.9.3, Ubuntu 24.04's packages) it doesn't: its process group reads as 0 and it can't be signalled as one.
- `docker exec` waits until every copy of the command's output is closed; `podman exec` returns at exit.
- Docker reports a missing `exec --workdir` on stdout.
- A missing container's errors contain `no such container`, in any case.
- `inspect --format` reads labels through `{{index .Config.Labels "<key>"}}`.
- Of repeated `--pids-limit` flags the last wins.
- Both refuse a second `--network` next to `--network none`.
- A `--tmpfs` mount is mode 1777, so a non-root `--user` can write it, also with `--read-only`.
- BusyBox's `kill` rejects `--` before a negative process group, as does dash's after `-0`.

Commands also rely on `exec --env NAME`, without `=`, taking `NAME`'s value from the client's own environment
and skipping it when it's unset there, as both CLIs document. The live run above hasn't re-checked that yet.
"""

from __future__ import annotations as _annotations

import hashlib
import json
import logging
import os
import posixpath
import re
import secrets
import shutil
import uuid
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import anyio
import anyio.to_thread

from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    SupportsCommands,
    WorkspaceBackend,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness._workspace_provider import (
    check_env_names,
    check_provider,
    check_timeout,
    command_argv,
    env_setting_script,
    lifecycle_span,
    stop_shielded,
)
from pydantic_ai_harness.computer_use import Display, SupportsDisplay
from pydantic_ai_harness.computer_use._display import checked_desktop_size
from pydantic_ai_harness.computer_use._x11 import DISPLAY, start_display_script, x11_display
from pydantic_ai_harness.resource_ledger import (
    ReleaseOutcome,
    ResourceEntry,
    ResourceEntryClosedError,
    ResourceKeyConflictError,
    ResourceLedger,
    ResourceLedgerError,
    ResourceOwner,
)

__all__ = ('DESKTOP_DOCKERFILE', 'DockerContainerBackend', 'remove_container')

logger = logging.getLogger(__name__)

PROVIDER = 'docker'

_READY = '__pydantic_ai_docker_ready__\n'
"""Printed on stderr before the command starts; anything before it is the `docker` client's own error."""
_DONE = re.compile(r'\n__pydantic_ai_docker_done__([0-9a-f]+):(\d+)\n')
"""Carries the command's exit status, so a container that dies mid-command isn't read as a result."""

_PID_DIR = '/run/pydantic-ai'
"""Where each command records its process ID, so a second `docker exec` can stop it on a timeout.

A tmpfs the backend mounts in every container it creates, rather than `/tmp`, which a command may clear and a
`--read-only` container can't write.
"""

_PIDS_LIMIT = '2048'
"""A new container's process limit, so a runaway fork loop can't exhaust the Docker host's.

`docker_args` can override it, such as with `['--pids-limit', '-1']` to remove it.
"""

_WRAPPER = f"""tag=$1
pidfile={_PID_DIR}/$tag.pid
stopped={_PID_DIR}/$tag.stopped
shift
for old in {_PID_DIR}/*.pid; do
    read -r pid 2> /dev/null < "$old" || continue
    [ -z "$pid" ] || kill -0 "$pid" 2> /dev/null || kill -0 "-$pid" 2> /dev/null || rm -f "$old"
done
if ! echo $$ 2> /dev/null > "$pidfile"; then
    echo "cannot write $pidfile, which stops the command on a timeout: {_PID_DIR} must be writable" >&2
    exit 1
fi
if [ -e "$stopped" ]; then
    rm -f "$pidfile" "$stopped"
    exit 143
fi
printf '%s' '{_READY}' >&2
trap : HUP INT TERM
(exec "$@")
status=$?
printf '\\n__pydantic_ai_docker_done__%s:%d\\n' "$tag" "$status" >&2
exit "$status"
"""
"""Runs as `sh -c WRAPPER sh <tag> <argv...>`: records its PID, marks the start, and reports the exit status.

The PID file outlives the command: background children that hold its output open keep its process group, and
`docker exec`, going, so a timeout still has a group to stop. Each wrapper first removes the files whose process
and group are both gone. An empty file is one another wrapper is still writing.

The command shares the wrapper's process group, so the wrapper catches SIGHUP, SIGINT and SIGTERM, which a
command may send its own group (`kill 0`), to still report the command's status. A caught signal is reset to its
default in the subshell, so the command gets the default handlers.

A subshell `exec` runs the program itself, never a builtin, and exits 127 when it's missing.
"""

_STOP = f"""pidfile={_PID_DIR}/$1.pid
stopped={_PID_DIR}/$1.stopped
: > "$stopped"
read -r pid 2> /dev/null < "$pidfile" || exit 0
[ -n "$pid" ] || exit 0
if kill -0 "-$pid" 2> /dev/null; then
    kill -KILL "-$pid" "$pid" 2> /dev/null
else
    read -r line 2> /dev/null < "/proc/$pid/stat"
    set -- ${{line##*) }}
    group=$3
    tree=" $pid "
    grew=1
    while [ -n "$grew" ]; do
        grew=
        for stat in /proc/[0-9]*/stat; do
            read -r line 2> /dev/null < "$stat" || continue
            set -- ${{line##*) }}
            proc=${{stat#/proc/}}
            proc=${{proc%/stat}}
            case "$tree" in
                *" $proc "*) ;;
                *" $2 "*) [ "$3" != "$group" ] || {{ tree="$tree$proc "; grew=1; }} ;;
            esac
        done
    done
    kill -KILL $tree 2> /dev/null
fi
rm -f "$pidfile" "$stopped"
exit 0"""
"""Stop the command recorded under the tag `$1`, and its process group.

A timeout can come before the wrapper has recorded its PID, even before it starts. So the stop first leaves a
`.stopped` marker, which a wrapper that records its PID afterwards finds before it starts the command: whichever
of the two comes second sees the other's file. A marker for a command that already finished stays behind, empty.

Everything before the `rm` is a shell builtin, so the stop still works when the command has used up the
container's process limit and nothing can fork. It kills at once: the command is already past its timeout.

A `docker exec` process leads a session of its own in runc and current crun, so its group is the command's; a
command that started a session of its own (the harness `Shell`'s jobs) is in another group and keeps running.
Where the exec has no group of its own (crun 1.14.1), the stop kills the process and those of its descendants that
share its group number, found by parent ID in `/proc`, so a command in a session of its own keeps running there too.
A descendant whose parent already exited has lost that link, and one forked after the scan isn't seen; both keep
running.
If the process's own `/proc` entry can't be read, its group is unknown and only the process itself is killed.
Groups are signalled as `kill -SIGNAL -PGID`, without `--`, which BusyBox's `kill` rejects, as does dash's after `-0`.
"""

_STOP_TIMEOUT = 2.0
"""Bounds how late a stopped command's timeout or cancellation is raised when the daemon stops answering."""

_LABEL = 'ai.pydantic.workspace'
"""Marks the containers this capability created; only those can be attached to or removed through a ref."""

_KEEPALIVE = 'while :; do sleep 86400; done'
"""The container's main process: it only has to outlive every command, and `--init` reaps their orphans."""

_CARRIED_ENV_PREFIX = '__PYDANTIC_AI_DOCKER_ENV_'
"""Names a command's variables have in the `docker` client's environment, before the container renames them."""

_CLIENT_ENV = (
    'DOCKER_HOST',
    'DOCKER_CONTEXT',
    'DOCKER_CONFIG',
    'DOCKER_CERT_PATH',
    'DOCKER_TLS_VERIFY',
    'SSH_AUTH_SOCK',
    'CONTAINER_HOST',
    'CONTAINERS_CONF',
    'XDG_RUNTIME_DIR',
)
"""Passed to the local `docker` client, on top of `LocalWorkspaceBackend`'s, so it finds the daemon it's configured for."""


def _after_ready(stderr: str) -> str:
    return stderr.partition(_READY)[2]


def _checked_env(env: Mapping[str, str]) -> dict[str, str]:
    check_env_names(env, reserved_prefix=_CARRIED_ENV_PREFIX)
    return dict(env)


def _runner() -> LocalWorkspaceBackend:
    """A local subprocess runner: it owns timeouts, output limits and killing `docker` on cancellation."""
    return LocalWorkspaceBackend('/', env={name: os.environ[name] for name in _CLIENT_ENV if name in os.environ})


def _is_missing(result: CommandResult) -> bool:
    return 'no such container' in result.stderr.lower()


async def _owned_state(
    runner: LocalWorkspaceBackend, executable: str, name: str, error: type[WorkspaceError]
) -> Literal['running', 'stopped', 'missing']:
    """The state of the container `name`, raising `error` unless this capability created it.

    A ref can come from message history, and the daemon serves every container on the machine: without this
    check, a crafted ref could run commands in, or remove, an unrelated container.
    """
    template = f'{{{{index .Config.Labels "{_LABEL}"}}}} {{{{.State.Running}}}}'
    result = await runner.run([executable, 'inspect', '--type', 'container', '--format', template, '--', name])
    if result.exit_code != 0:
        if _is_missing(result):
            return 'missing'
        raise error(f'could not inspect container {name}: {result.stderr.strip()}')
    label, _, running = result.stdout.strip().rpartition(' ')
    if label != 'true':
        raise error(f'container {name} was not created by `DockerContainer`: it lacks the label {_LABEL}=true')
    return 'running' if running == 'true' else 'stopped'


def resolve_executable(executable: str) -> str:
    """The container CLI's path on `PATH` now.

    A `docker` that appears on `PATH` later, such as in a mounted project's virtualenv, then isn't the one that runs.
    """
    path = shutil.which(executable)
    return os.path.abspath(path) if path else executable


def _local_machine_id() -> str:
    for path in ('/etc/machine-id', '/var/lib/dbus/machine-id'):
        try:
            machine_id = Path(path).read_text(encoding='utf-8').strip()
        except OSError:
            continue
        if machine_id:
            return machine_id
    return f'{uuid.getnode():012x}'


def _podman_host_anchor(error: type[WorkspaceError]) -> str:
    """Stable anchor distinguishing local machines or remote Podman endpoints that share default hostname/storage.

    Local Unix sockets (`unix://...`) and loopback endpoints use the local machine ID so a worker
    using `DOCKER_HOST=unix:///run/podman/podman.sock` matches a native `podman` sweeper on the same
    host while two machines sharing the same socket path still get distinct identities. Remote URLs
    strip userinfo so credentials are never recorded in ledger entry data or error messages.
    """
    if remote := os.environ.get('CONTAINER_HOST') or os.environ.get('DOCKER_HOST'):
        parsed = urlparse(remote)
        if parsed.scheme != 'unix' and parsed.hostname not in (None, 'localhost', '127.0.0.1', '::1'):
            try:
                raw_port = parsed.port
            except ValueError as exc:
                raise error('CONTAINER_HOST / DOCKER_HOST contains an invalid port number') from exc
            port = f':{raw_port}' if raw_port is not None else ''
            return f'{parsed.scheme}://{parsed.hostname}{port}{parsed.path}'
    return _local_machine_id()


def _version_is_podman(version: dict[str, Any] | None) -> bool:
    """Detect Podman behind the Docker CLI from `docker version --format '{{json .}}'`."""
    if not isinstance(version, dict):
        return False
    server = version.get('Server')
    if not isinstance(server, dict):
        return False
    platform = server.get('Platform')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if isinstance(platform, dict) and 'podman' in str(platform.get('Name', '')).lower():  # pyright: ignore[reportUnknownMemberType,reportUnknownArgumentType]
        return True
    components = server.get('Components')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
    if isinstance(components, list):
        for comp in components:  # pyright: ignore[reportUnknownVariableType]
            if isinstance(comp, dict):
                comp_name = comp.get('Name')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
                if isinstance(comp_name, str) and 'podman' in comp_name.lower():
                    return True
    return False


def _parse_daemon_identity(
    info: dict[str, Any], *, version: dict[str, Any] | None = None, error: type[WorkspaceError] = WorkspaceError
) -> str | None:
    """Derive a stable daemon/store identity from `info` and `version` JSON across Docker and Podman.

    - Native Podman CLI (`podman info`) exposes `host.hostname` and `store.graphRoot` (and has no `ID`).
    - Docker CLI talking to a Podman compatibility socket returns a random `ID` on every `info` request;
      we detect it via `docker version` (`Server.Components` / `Server.Platform.Name`) and use
      `(_podman_host_anchor(), Name, DockerRootDir)` instead of the ephemeral `ID`.
    - Real Docker daemons expose a stable top-level `ID`.
    """
    store = info.get('store')
    host = info.get('host')
    if isinstance(store, dict) and isinstance(host, dict):
        hostname = host.get('hostname')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        graph_root = store.get('graphRoot')  # pyright: ignore[reportUnknownMemberType,reportUnknownVariableType]
        if isinstance(hostname, str) and hostname and isinstance(graph_root, str) and graph_root:
            return f'podman:{_podman_host_anchor(error)}:{hostname}:{graph_root}'

    if _version_is_podman(version):
        name = info.get('Name')
        root = info.get('DockerRootDir')
        if isinstance(name, str) and name and isinstance(root, str) and root:
            return f'podman:{_podman_host_anchor(error)}:{name}:{root}'
        # Never fall through to Podman's ephemeral per-request `ID` when Name/DockerRootDir are missing.
        return None

    docker_id = info.get('ID')
    if isinstance(docker_id, str) and docker_id:
        return f'docker:{docker_id}'
    return None


async def _daemon_id(runner: LocalWorkspaceBackend, executable: str, error: type[WorkspaceError]) -> str:
    """Identify the Docker or Podman daemon that `executable` talks to, so cross-host releases fail loudly."""
    result = await runner.run([executable, 'info', '--format', '{{json .}}'])
    if result.exit_code != 0:
        reason = result.stderr.strip() or result.stdout.strip() or f'exit code {result.exit_code}'
        raise error(f'could not identify container daemon via {executable}: {reason}')
    try:
        parsed: Any = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise error(f'could not parse `{executable} info --format {{{{json .}}}}` output: {exc}') from exc
    if not isinstance(parsed, dict):
        raise error(f'could not determine a stable daemon identity from `{executable} info`')

    # For Docker-shaped info (top-level `ID`), also check `version` so a Docker CLI connected to a
    # Podman compatibility socket is never mistaken for a real Docker daemon (Podman sends a fresh
    # random UUID in `info.ID` on every call).
    version_parsed: dict[str, Any] | None = None
    if 'ID' in parsed and not (isinstance(parsed.get('store'), dict) and isinstance(parsed.get('host'), dict)):  # pyright: ignore[reportUnknownMemberType]
        ver_result = await runner.run([executable, 'version', '--format', '{{json .}}'])
        if ver_result.exit_code != 0:
            reason = ver_result.stderr.strip() or ver_result.stdout.strip() or f'exit code {ver_result.exit_code}'
            raise error(f'could not identify container daemon via `{executable} version`: {reason}')
        try:
            ver_json: Any = json.loads(ver_result.stdout)
        except json.JSONDecodeError as exc:
            raise error(f'could not parse `{executable} version --format {{{{json .}}}}` output: {exc}') from exc
        if not isinstance(ver_json, dict):
            raise error(f'could not parse `{executable} version` JSON output as an object')
        version_parsed = ver_json  # pyright: ignore[reportUnknownVariableType]

    if (daemon_id := _parse_daemon_identity(parsed, version=version_parsed, error=error)) is None:  # pyright: ignore[reportUnknownArgumentType]
        raise error(f'could not determine a stable daemon identity from `{executable} info`')
    return daemon_id


async def verify_daemon_id(expected_daemon_id: str, *, executable: str = 'docker', container_name: str = '') -> None:
    """Verify `executable` is connected to `expected_daemon_id`, raising `WorkspaceError` on mismatch."""
    resolved = await anyio.to_thread.run_sync(resolve_executable, executable)
    current_daemon = await _daemon_id(_runner(), resolved, WorkspaceError)
    if current_daemon != expected_daemon_id:
        subject = f'container {container_name}' if container_name else 'tracked container'
        raise WorkspaceError(
            f'{subject} belongs to Docker daemon {expected_daemon_id!r}, '
            f'but {resolved} is connected to {current_daemon!r}'
        )


async def remove_container(
    name: str, *, executable: str = 'docker', expected_daemon_id: str | None = None
) -> ReleaseOutcome:
    """Remove a container this capability created, with its anonymous volumes; a missing one returns `'not_found'`."""
    executable = await anyio.to_thread.run_sync(resolve_executable, executable)
    runner = _runner()
    if expected_daemon_id is not None:
        await verify_daemon_id(expected_daemon_id, executable=executable, container_name=name)
    if await _owned_state(runner, executable, name, WorkspaceError) == 'missing':
        return 'not_found'
    result = await runner.run([executable, 'rm', '--force', '--volumes', '--', name])
    if result.exit_code != 0:
        if _is_missing(result):
            return 'not_found'
        raise WorkspaceError(f'could not remove container {name}: {result.stderr.strip()}')
    return 'released'


DESKTOP_DOCKERFILE = files('pydantic_ai_harness.docker_container').joinpath('desktop.Dockerfile').read_text()
"""The Dockerfile of the image `DockerContainer(desktop=True)` builds on first use. The image has an X server, a window
manager, a panel with buttons that open Firefox and a terminal, and fonts for most languages. The window manager's and
panel's settings are written when the display starts."""

_DESKTOP_IMAGE_TAG = f'pydantic-ai-desktop:{hashlib.sha256(DESKTOP_DOCKERFILE.encode()).hexdigest()[:12]}'


_START_DESKTOP = start_display_script(f'{_PID_DIR}/xvfb.log')
"""Starts the container's display and desktop at the size `$1` names."""


async def _ensure_desktop_image(runner: LocalWorkspaceBackend, executable: str) -> None:
    """Build the desktop image from `DESKTOP_DOCKERFILE` unless this machine has it."""
    if (await runner.run([executable, 'image', 'inspect', '--', _DESKTOP_IMAGE_TAG])).exit_code == 0:
        return
    # The Dockerfile copies nothing in, so it goes on stdin with no build context. Docker documents `build -` for this.
    # Podman's docs don't, but buildah's `stdinToDirectory` reads stdin there as the Dockerfile. The runner gives a
    # command no stdin, so `sh` pipes it in.
    build_script = 'printf %s "$1" | "$2" build --tag "$3" -'
    result = await runner.run(['/bin/sh', '-c', build_script, 'sh', DESKTOP_DOCKERFILE, executable, _DESKTOP_IMAGE_TAG])
    if result.exit_code != 0:
        raise WorkspaceUnavailableError(f'could not build the desktop image: {result.stderr.strip()[-2000:]}')


def _validate_docker_backend_args(
    *,
    image: str | None,
    ref: WorkspaceRef | None,
    working_dir: str | None,
    docker_args: Sequence[str],
    ledger: ResourceLedger | None,
    owner: ResourceOwner | None,
) -> None:
    if (image is None) == (ref is None):
        raise ValueError('pass exactly one of `image`, to create a container, or `ref`, to attach to one')
    if owner is not None and ledger is None:
        raise ValueError('`owner` requires `ledger` to be set')
    if ledger is not None and ref is None and owner is None:
        raise ValueError('pass `owner` with `ledger` when creating a container')
    if ref is not None:
        check_provider(ref, PROVIDER)
    if image is not None and (not image or image.startswith('-')):
        raise ValueError(f'image must be an image reference, got {image!r}')
    if working_dir is not None and not posixpath.isabs(working_dir):
        raise ValueError(f'working_dir must be an absolute path in the container, got {working_dir!r}')
    if isinstance(docker_args, str):
        raise TypeError('docker_args must be a sequence of arguments, not a string')


class DockerContainerBackend(WorkspaceBackend, SupportsCommands, SupportsDisplay):
    """Run commands in a local Docker container, created on first use, through the `docker` CLI.

    The image needs a POSIX `sh` and the usual file utilities; its own entrypoint and command don't run. A
    `podman` binary works too, through `executable`.

    Built without a ref, the first operation creates a container; built with one, it starts that container
    if it is stopped and raises [`WorkspaceUnavailableError`][pydantic_ai.workspaces.WorkspaceUnavailableError]
    if it is gone. The backend never removes the container: call
    [`DockerContainer.destroy`][pydantic_ai_harness.docker_container.DockerContainer.destroy] with its ref.

    With `desktop`, the container gets a desktop on first use. The image then needs `xdotool`, `xwininfo` (Debian's
    `x11-utils`), `scrot`, `setsid`, Xvfb unless an X server runs, and `fluxbox`, `tint2` and `xterm` for the desktop,
    which the first use installs with `apt-get` if it can.

    Args:
        image: The image for a new container. Pass it or `ref`, not both. With `desktop=True`, leave both out to
            use an image built from `DESKTOP_DOCKERFILE` on first use.
        ref: A `WorkspaceRef(provider='docker', id=<container name>)` to attach to instead of creating one.
        working_dir: The absolute directory in the container where commands start and relative paths
            resolve; created on first use if the container doesn't have it. `None` uses the image's own
            (`WORKDIR`, or `/`).
        env: Environment variables for every command, on top of the image's. With a desktop, `DISPLAY` is set too.
            The per-call `env` goes on top.
        allow_internet_access: Whether a new container gets outbound network access, including this machine's
            local network; `False` runs it with `--network none`.
        docker_args: Extra `docker run` arguments for a new container, such as `['--memory', '2g']` or
            `['--volume', f'{project}:/workspace']`. Pass `--network` only with `allow_internet_access=True`. They
            can't change the container's name, workspace label or entrypoint. A `--pids-limit` here replaces the
            default of 2048.
        executable: The container CLI to run, such as `'podman'`.
        desktop: Whether the container has a display for [`ComputerUse`][pydantic_ai_harness.computer_use.ComputerUse]:
            `True` for 1280x800, or its `(width, height)`.
        ledger: Optional [`ResourceLedger`][pydantic_ai_harness.resource_ledger.ResourceLedger] to record
            created containers before running `docker run` and attach them once started. Requires `owner`
            when creating a container (`ref is None`); when resuming by `ref`, `owner` may be omitted.
        owner: [`ResourceOwner`][pydantic_ai_harness.resource_ledger.ResourceOwner] under which created
            containers are recorded in `ledger`. Requires `ledger`.
    """

    def __init__(
        self,
        *,
        image: str | None = None,
        ref: WorkspaceRef | None = None,
        working_dir: str | None = '/workspace',
        env: Mapping[str, str] | None = None,
        allow_internet_access: bool = True,
        docker_args: Sequence[str] = (),
        executable: str = 'docker',
        desktop: bool | tuple[int, int] = False,
        ledger: ResourceLedger | None = None,
        owner: ResourceOwner | None = None,
    ):
        if desktop and image is None and ref is None:
            image = _DESKTOP_IMAGE_TAG  # built just before its container is first created
        _validate_docker_backend_args(
            image=image,
            ref=ref,
            working_dir=working_dir,
            docker_args=docker_args,
            ledger=ledger,
            owner=owner,
        )
        self._image = image
        self._ref = ref
        self._display = x11_display(
            self._run_argv,
            checked_desktop_size(desktop),
            lambda: f'Docker workspace {self._name}',
            start_script=_START_DESKTOP,
        )
        self._working_dir = None if working_dir is None else posixpath.normpath(working_dir)
        self._env = _checked_env({**({'DISPLAY': DISPLAY} if self._display else {}), **(env or {})})
        self._allow_internet_access = allow_internet_access
        self._docker_args = tuple(docker_args)
        self._executable = resolve_executable(executable)
        self._runner = _runner()
        self._lock = anyio.Lock()
        self._resolved_working_dir: str | None = None
        self._creating = False
        self._ledger = ledger
        self._owner = owner
        self._ledger_pending_attach: tuple[str, str] | None = None
        self._ledger_cleanup_pending: bool = False
        self._ledger_closed: bool = False
        self._daemon_id_cache: str | None = None

    @property
    def ref(self) -> WorkspaceRef | None:
        """`WorkspaceRef(provider='docker', id=<container name>)`, set when the first operation starts creating the container."""
        return self._ref

    async def working_dir(self) -> str:
        return await self._acquire()

    async def _check_resumed_not_releasing(self) -> ResourceEntry | None:
        """Look up `self._ref.id` in `self._ledger` regardless of owner before starting a resumed container."""
        if self._ledger is None or self._ref is None:
            return None
        try:
            entry = await self._ledger.get(self._ref.id)
        except Exception as error:
            raise ResourceLedgerError(f'Could not read resource ledger entry {self._ref.id!r}: {error}') from error
        if entry is not None and entry.provider == PROVIDER and entry.releasing:
            self._ledger_closed = True
            raise WorkspaceUnavailableError(
                f'Docker workspace {self._ref.id} has been claimed for release and is no longer available.'
            )
        return entry

    async def _reconcile_resumed_ledger(self, entry: ResourceEntry | None) -> None:
        """Complete an unattached ledger entry for a container resumed by `ref`, keeping its original owner."""
        if self._ledger is None or entry is None or entry.provider != PROVIDER or entry.attached:
            return
        if self._daemon_id_cache is None:
            self._daemon_id_cache = await _daemon_id(self._runner, self._executable, WorkspaceUnavailableError)
        try:
            await self._ledger.attach(
                entry.key, {'name': entry.key, 'daemon_id': self._daemon_id_cache}, resource_id=entry.key
            )
        except ResourceEntryClosedError as error:
            self._ledger_closed = True
            raise WorkspaceUnavailableError(f'Docker workspace {entry.key} ledger entry was closed.') from error
        except Exception as error:
            raise ResourceLedgerError(
                f'Could not attach resumed Docker container {entry.key!r} to ledger: {error}'
            ) from error

    async def _retry_pending_cleanup(self) -> None:
        """Retry removing a container whose ledger entry was closed early; refuse all work until cleaned up."""
        ref = self._ref
        assert ref is not None
        try:
            await remove_container(ref.id, executable=self._executable)
        except Exception as exc:
            raise WorkspaceUnavailableError(
                f'Docker workspace {ref.id} was closed before attachment completed and removal still '
                f'failed ({exc}); `backend.ref` still holds its ID.'
            ) from exc
        self._ref = None
        self._ledger_cleanup_pending = False
        raise WorkspaceUnavailableError(
            f'Docker workspace {ref.id} was closed before attachment completed and has now been removed.'
        )

    async def _complete_ledger_attach(self) -> None:
        """Attach a newly created container to `self._ledger`; remove and latch closed if claimed/closed early."""
        if self._ledger is None or self._ledger_pending_attach is None:
            return
        key, daemon_id = self._ledger_pending_attach
        try:
            await self._ledger.attach(key, {'name': key, 'daemon_id': daemon_id}, resource_id=key)
        except ResourceEntryClosedError as error:
            # Latch BOTH `_ledger_closed` and `_ledger_cleanup_pending` BEFORE awaiting removal so even a
            # native `Task.cancel()` (which pierces AnyIO shields) leaves cleanup pending on retry.
            self._ledger_pending_attach = None
            self._creating = False
            self._ledger_closed = True
            self._ledger_cleanup_pending = True
            remove_error: Exception | None = None
            with anyio.CancelScope(shield=True):
                try:
                    await remove_container(key, executable=self._executable)
                except Exception as exc:
                    remove_error = exc
                    logger.warning(
                        'Could not remove Docker container %s whose ledger entry was closed before attach',
                        key,
                        exc_info=True,
                    )
            if remove_error is None:
                self._ref = None
                self._ledger_cleanup_pending = False
                raise WorkspaceUnavailableError(
                    f'Docker workspace {key} ledger entry was closed before creation attached; '
                    'the container was removed.'
                ) from error
            raise WorkspaceUnavailableError(
                f'Docker workspace {key} ledger entry was closed before creation attached, '
                f'and automatic removal failed ({remove_error}); `backend.ref` still holds its ID.'
            ) from error
        except Exception as error:
            raise ResourceLedgerError(f'Could not attach Docker container {key!r} to ledger: {error}') from error
        self._ledger_pending_attach = None

    async def _ensure_container_ready(self) -> None:
        """Create or start the container and reconcile or attach its ledger entry."""
        if self._ref is None:
            await self._create()
        else:
            resumed_entry = await self._check_resumed_not_releasing() if self._ledger_pending_attach is None else None
            await self._start()
            if self._ledger_pending_attach is None:
                await self._reconcile_resumed_ledger(resumed_entry)
        await self._complete_ledger_attach()

    async def _acquire(self) -> str:
        """Create or start the container once, however many first operations race, and return the working directory."""
        async with self._lock:
            if self._ledger_cleanup_pending:
                await self._retry_pending_cleanup()
            if self._ledger_closed:
                raise WorkspaceUnavailableError(
                    'Docker workspace ledger entry was closed; this workspace is unavailable.'
                )
            if self._resolved_working_dir is None:
                with lifecycle_span(self, PROVIDER, attach=self._ref is not None):
                    await self._ensure_container_ready()
                    # Created here rather than by `docker run --workdir`, which Podman refuses for a missing directory.
                    if self._working_dir is None:
                        result = await self._exec(['sh', '-c', 'pwd -P'], env={}, timeout=None, workdir=None)
                    else:
                        script = 'mkdir -p "$1" && cd "$1" && pwd -P'
                        result = await self._exec(
                            ['sh', '-c', script, 'sh', self._working_dir], env={}, timeout=None, workdir='/'
                        )
                    printed = result.stdout.removesuffix('\n')
                    if result.exit_code != 0 or not posixpath.isabs(printed):
                        raise WorkspaceError(
                            f'could not create or enter the working directory of Docker workspace {self._name}: '
                            f'exit code {result.exit_code}: {result.stderr.strip() or result.stdout!r}'
                        )
                    self._resolved_working_dir = printed
            return self._resolved_working_dir

    @property
    def _name(self) -> str:
        assert self._ref is not None
        return self._ref.id

    async def _create(self) -> None:
        assert self._image is not None
        if self._image == _DESKTOP_IMAGE_TAG:
            await _ensure_desktop_image(self._runner, self._executable)
        name = f'pydantic-ai-{secrets.token_hex(6)}' if self._ref is None else self._ref.id
        if self._ledger is not None:
            assert self._owner is not None
            if self._daemon_id_cache is None:
                self._daemon_id_cache = await _daemon_id(self._runner, self._executable, WorkspaceUnavailableError)
            daemon_id = self._daemon_id_cache
            # Always open before `docker run` (including retries after a cancelled create where `_ref`
            # is already set, in case a sweeper closed the prior entry in the meantime).
            try:
                await self._ledger.open(
                    name,
                    provider=PROVIDER,
                    owner=self._owner,
                    data={'name': name, 'daemon_id': daemon_id},
                )
            except ResourceKeyConflictError:
                raise
            except ResourceEntryClosedError as error:
                self._ledger_closed = True
                raise WorkspaceUnavailableError(
                    f'Docker workspace ledger entry {name!r} was claimed for release; creation cancelled.'
                ) from error
            except Exception as error:
                raise ResourceLedgerError(f'Could not open resource ledger entry {name!r}: {error}') from error
            self._ledger_pending_attach = (name, daemon_id)
        if self._ref is None:
            # Set before `docker run` (after `open` succeeds): the daemon may create the container even if
            # the client is cancelled, and whoever holds the ref can then remove it.
            self._ref = WorkspaceRef(provider=PROVIDER, id=name)
        argv = [
            self._executable,
            'run',
            '--detach',
            '--init',
            *([] if self._allow_internet_access else ['--network', 'none']),
            # Before `docker_args`, so a `--pids-limit` there wins.
            '--pids-limit',
            _PIDS_LIMIT,
            *self._docker_args,
            # After `docker_args`, whose later values would otherwise win: the backend relies on these.
            '--name',
            self._name,
            '--label',
            f'{_LABEL}=true',
            '--tmpfs',
            _PID_DIR,
            '--entrypoint',
            'sh',
            '--',
            self._image,
            '-c',
            _KEEPALIVE,
        ]
        # Stays set if the client is cancelled, when the daemon may or may not go on to create the container.
        self._creating = True
        result = await self._runner.run(argv)
        self._creating = False
        if result.exit_code != 0:
            error = f'could not create a container from {self._image}: {result.stderr.strip()}'
            # Keep the ref only for a container that exists but didn't start, so it isn't recorded for a later run
            # that would find nothing: the next use then creates a fresh one.
            inspected = await self._runner.run([self._executable, 'inspect', '--type', 'container', '--', self._name])
            if inspected.exit_code != 0:
                # Clear local `_ref` so the next call creates a fresh container, but leave any open
                # ledger entry for `sweep_abandoned_resources` after its grace period in case a client
                # disconnect left the daemon still creating the container.
                self._ref = None
                self._ledger_pending_attach = None
            raise WorkspaceUnavailableError(error)

    async def _start(self) -> None:
        state = await _owned_state(self._runner, self._executable, self._name, WorkspaceUnavailableError)
        if state == 'missing' and self._creating:
            # This backend's `docker run` was cancelled before the container existed: run it again under the same
            # name, which Docker refuses if the first one created it after all.
            await self._create()
            return
        if state == 'missing':
            raise WorkspaceUnavailableError(f'Docker workspace {self._name} is unavailable: no such container')
        if state == 'running':
            return
        result = await self._runner.run([self._executable, 'start', '--', self._name])
        if result.exit_code != 0:
            raise WorkspaceUnavailableError(f'Docker workspace {self._name} is unavailable: {result.stderr.strip()}')

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        check_timeout(timeout)
        argv = command_argv(command, shell)
        checked_env = _checked_env(env or {})
        if self._display is not None:
            # Started first, so a program the command opens shows on the screen.
            await self._display.start()
        return await self._run_argv(argv, env=checked_env, timeout=timeout)

    async def _run_argv(self, argv: list[str], *, env: Mapping[str, str], timeout: float | None) -> CommandResult:
        """Run `argv` in the container without starting its display, as the display's own commands do.

        The names in `env` are already checked. `run` checks the names a caller passes, and the display's own names
        are valid.
        """
        merged_env = {**self._env, **env}
        # The first command also creates the container, which isn't bounded by the command's timeout:
        # pulling an image can take minutes.
        # Commands start where `working_dir()` says they do, even if a symlink on the way changes.
        workdir = await self._acquire()
        return await self._exec(argv, env=merged_env, timeout=timeout, workdir=workdir)

    async def _exec(
        self, argv: Sequence[str], *, env: Mapping[str, str], timeout: float | None, workdir: str | None
    ) -> CommandResult:
        tag = secrets.token_hex(8)
        # The values reach `docker` in its environment, which only this user can read, not on its command line,
        # which every local user can (`ps`). They travel under names of our own, which `docker` itself doesn't read,
        # and get their real names inside the container.
        carried = {f'{_CARRIED_ENV_PREFIX}{index}': value for index, value in enumerate(env.values())}
        env_args = [arg for name in carried for arg in ('--env', name)]
        setting = ['sh', '-c', env_setting_script(list(env), list(carried)), 'sh'] if carried else []
        workdir_args = [] if workdir is None else ['--workdir', workdir]
        docker = [self._executable, 'exec', *workdir_args, *env_args, self._name]
        try:
            result = await self._runner.run(
                [*docker, *setting, 'sh', '-c', _WRAPPER, 'sh', tag, *argv], env=carried, timeout=timeout
            )
        except anyio.get_cancelled_exc_class():
            await self._stop(tag)
            raise
        except WorkspaceTimeoutError as error:
            await self._stop(tag)
            raise WorkspaceTimeoutError(str(error), stdout=error.stdout, stderr=_after_ready(error.stderr)) from error
        except WorkspaceOutputLimitError as error:
            await self._stop(tag)
            raise WorkspaceOutputLimitError(
                "Docker workspace output exceeded its 10 MiB safety limit; redirect the command's output to a "
                'file and read part of it instead',
                limit=error.limit,
                stdout=error.stdout,
                stderr=_after_ready(error.stderr),
            ) from error
        before, ready, stderr = result.stderr.partition(_READY)
        if not ready:
            # Docker prints some of its own errors, such as a missing `--workdir`, on stdout.
            reason = (
                before.strip()
                or result.stdout.strip()
                or f'`{posixpath.basename(self._executable)} exec` exited with code {result.exit_code}'
            )
            raise WorkspaceUnavailableError(f'Docker workspace {self._name} is unavailable: {reason}')
        # The command can learn its tag from the PID directory and print a marker of its own, so the wrapper's is
        # the last one with the tag whose status is also `docker exec`'s exit code, which the wrapper exits with.
        done = next(
            (
                marker
                for marker in reversed(list(_DONE.finditer(stderr)))
                if marker[1] == tag and int(marker[2]) == result.exit_code
            ),
            None,
        )
        if done is None:
            raise WorkspaceUnavailableError(f'Docker workspace {self._name}: the container stopped during the command')
        return CommandResult(
            exit_code=int(done[2]), stdout=result.stdout, stderr=stderr[: done.start()] + stderr[done.end() :]
        )

    async def _stop(self, tag: str) -> None:
        # Killing the local `docker exec` client leaves the command running in the container, so a second
        # exec stops it. Best effort: a daemon that stalls now has nothing to report.
        argv = [self._executable, 'exec', '--workdir', '/', self._name, 'sh', '-c', _STOP, 'sh', tag]
        await stop_shielded(lambda: self._runner.run(argv), grace=_STOP_TIMEOUT)

    @property
    def display(self) -> Display | None:
        """The container's display, when created with `desktop=True`."""
        return self._display
