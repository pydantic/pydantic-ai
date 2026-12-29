"""Detached command runner over Azure Container Apps' blocking `SandboxClient.exec`.

`SandboxClient.exec` blocks until exit and accepts no timeout, environment, stdin, or cancel signal (and
`start_exec_session`'s `close()` guarantees only WebSocket cleanup, not remote process termination). Each command
therefore runs in its own session (`setsid -f`), with a mode-700 launcher script that unlinks itself before `exec`
(keeping env values out of the long-lived supervisor's argv while preserving `SIGINT = SIG_DFL` and the original
umask; the brief launch `exec` call itself still carries the encoded script over HTTPS), polled until exit,
supervisor death, or output-limit breach, and stopped with a verified `SIGKILL` to its process group.
"""

from __future__ import annotations

import base64
import shlex
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NoReturn, TypeVar

import anyio

from pydantic_ai.workspaces import CommandResult, WorkspaceError, WorkspaceOutputLimitError
from pydantic_ai_harness._workspace_provider import (
    EXEC_SCRIPT,
    check_env,
    check_timeout,
    command_argv,
    command_deadline,
    stop_shielded,
)

from ._lifecycle import (
    TEARDOWN_TIMEOUT,
    NotRunningError,
    SandboxSession,
    is_transient_error,
)

if TYPE_CHECKING:
    from azure.containerapps.sandbox.aio import SandboxClient

    from pydantic_ai.workspaces import WorkspaceCommand

_T = TypeVar('_T')

# How long one poll waits in the sandbox for a command to exit before reporting `running`.
_WAIT_SECONDS = 10
_WAIT_TRANSIENT_RETRIES = 3
_WAIT_RETRY_DELAY = 0.5
_STARTUP_TIMEOUT = 30.0
_STOP_GRACE = 15

_MAX_OUTPUT_BYTES = 10 * 1024 * 1024
_CAPTURE_CHUNK_BYTES = 512 * 1024
_OUTPUT_PREVIEW_BYTES = 64 * 1024
_PARTIAL_OUTPUT_BYTES = 4096

_NO_SETSID = 'the sandbox image has no `setsid`, which stopping a command on timeout or cancellation needs'

# A process's start time, which with its PID names it uniquely so a stop never kills a reused PID.
# `/proc/<pid>/stat` is read whole because a command name may hold spaces; starttime is the 20th field after `)`.
# `ps` keeps the host-backed test fake working on macOS.
_IDENTIFY = (
    '_pydantic_ai_start() { '
    'if [ -r "/proc/$1/stat" ]; then '
    '_s=$(cat "/proc/$1/stat" 2>/dev/null) || return 0; _s=${_s##*) }; set -- $_s; echo "${20}"; '
    'else LC_ALL=C ps -o lstart= -p "$1" 2>/dev/null | tr -d \' \'; fi; }; '
)

# Run as `setsid -f /bin/sh -c _JOB sh <directory> <saved-umask>`: publishes its PID and start time atomically,
# honors a pre-start stop marker, creates mode-600 output files, restores the original umask, runs the self-deleting
# `$D/run` wrapper in the foreground (preserving SIGINT=SIG_DFL), and publishes the exit status atomically last.
_JOB = (
    _IDENTIFY + 'D=$1; U=$2; [ ! -e "$D/stop" ] || exit 0; '
    'echo "$$ $(_pydantic_ai_start $$)" > "$D/pid.tmp" && mv "$D/pid.tmp" "$D/pid"; '
    '[ ! -e "$D/stop" ] || exit 0; '
    ': > "$D/out"; : > "$D/err"; umask "$U"; '
    '"$D/run" </dev/null >"$D/out" 2>"$D/err"; echo $? > "$D/rc.tmp" && mv "$D/rc.tmp" "$D/rc"'
)


def _runner_script(argv: Sequence[str], *, shell: bool, env: Mapping[str, str], cwd: str) -> str:
    """Self-deleting mode-700 script inside `$D` that chdirs, applies env via `env --`, and execs the target."""
    assignments = [f'{name}={value}' for name, value in env.items()]
    if not shell and argv and '=' not in argv[0] and not argv[0].startswith('-'):
        target_argv = list(argv)
    else:
        target_argv = ['/bin/sh', '-c', EXEC_SCRIPT, 'sh', *argv]
    # Run `cd -P` before `env --` so caller `PWD` overlays survive and `env` resolves on the sandbox's original PATH.
    exec_cmd = shlex.join(['env', '--', *assignments, *target_argv]) if assignments else shlex.join(target_argv)
    return f'#!/bin/sh\nrm -f -- "$0"\ncd -P -- {shlex.quote(cwd)} || exit 1\nexec {exec_cmd}\n'


def _launch_script(directory: str, runner_script: str, cwd: str) -> str:
    quoted = shlex.quote(directory)
    encoded = base64.b64encode(runner_script.encode()).decode('ascii')
    return (
        f'command -v setsid >/dev/null 2>&1 || {{ echo {shlex.quote(_NO_SETSID)} >&2; exit 1; }}; '
        f'cd -P -- {shlex.quote(cwd)} || exit 1; '
        f'_u=$(umask); umask 077; mkdir -m 700 -- {quoted} || exit 1; '
        f'printf %s {shlex.quote(encoded)} | base64 -d > {quoted}/run && chmod 700 {quoted}/run || exit 1; '
        f'setsid -f /bin/sh -c {shlex.quote(_JOB)} sh {quoted} "$_u" </dev/null >/dev/null 2>&1'
    )


def _stop_script(directory: str, *, remove: bool = True) -> str:
    """Fence late launches, verify leader identity, SIGKILL the process group, print output tails, and clean up."""
    quoted = shlex.quote(directory)
    cleanup = 'rm -rf -- "$D"; ' if remove else ''
    return (
        f'{_IDENTIFY}D={quoted}; umask 077; mkdir -p -- "$D" && : > "$D/stop"; i=0; '
        'while [ ! -s "$D/pid" ] && [ ! -e "$D/rc" ] && [ -e "$D/run" ] && [ "$i" -lt 50 ]; do '
        'sleep 0.1; i=$((i+1)); done; '
        'if [ ! -e "$D/rc" ] && [ -s "$D/pid" ]; then read p t < "$D/pid"; s=$(_pydantic_ai_start "$p"); '
        'if [ -n "$t" ] && { [ -z "$s" ] || [ "$s" = "$t" ]; }; then '
        'kill -KILL -"$p" 2>/dev/null || kill -KILL "$p" 2>/dev/null; fi; fi; '
        f'tail -c {_PARTIAL_OUTPUT_BYTES} "$D/out" 2>/dev/null | base64 | tr -d "\\n"; echo; '
        f'tail -c {_PARTIAL_OUTPUT_BYTES} "$D/err" 2>/dev/null | base64 | tr -d "\\n"; echo; '
        f'{cleanup}true'
    )


def _decode_tails(printed: str) -> tuple[str, str]:
    lines = [*printed.splitlines(), '', ''][:2]
    decoded: list[str] = []
    for line in lines:
        try:
            decoded.append(base64.b64decode(line.strip(), validate=True).decode(errors='replace'))
        except ValueError:
            decoded.append('')
    return decoded[0], decoded[1]


async def _run_repeatable(
    session: SandboxSession,
    sandbox: SandboxClient,
    call: Callable[[SandboxClient], Awaitable[_T]],
    *,
    stopped_message: str,
) -> tuple[SandboxClient, _T]:
    """Run an idempotent poll or capture read, recovering once on 409 and retrying transient transport errors."""
    attempt = 0
    resumed = False
    while True:
        try:
            return sandbox, await call(sandbox)
        except NotRunningError as error:
            if not resumed:
                resumed = True
                sandbox = await session.resume()
                continue
            raise WorkspaceError(stopped_message.format(sandbox_id=sandbox.sandbox_id)) from error
        except Exception as error:
            if attempt < _WAIT_TRANSIENT_RETRIES and is_transient_error(error):
                attempt += 1
                await anyio.sleep(_WAIT_RETRY_DELAY * attempt)
                continue
            raise


async def _send_launch(session: SandboxSession, sandbox: SandboxClient, launch: str) -> SandboxClient:
    result = await session.exec(sandbox, launch)
    if result.exit_code != 0:
        raise WorkspaceError(
            f'Could not start the command in Azure Container Apps sandbox {sandbox.sandbox_id!r}: '
            f'{result.stderr.strip()}'
        )
    return sandbox


async def _wait_once(session: SandboxSession, sandbox: SandboxClient, directory: str) -> tuple[SandboxClient, str]:
    """Poll up to `_WAIT_SECONDS`, enforcing the live output cap and detecting supervisor death."""
    quoted = shlex.quote(directory)
    polls = _WAIT_SECONDS * 10
    script = (
        f'{_IDENTIFY}D={quoted}; '
        '_size() { [ ! -L "$1" ] && [ -f "$1" ] && wc -c < "$1" 2>/dev/null || echo 0; }; '
        f'i=0; while [ ! -e "$D/rc" ] && [ -d "$D" ] && [ "$i" -lt {polls} ]; do '
        'os=$(_size "$D/out"); es=$(_size "$D/err"); '
        f'if [ $((os + es)) -gt {_MAX_OUTPUT_BYTES} ]; then echo "limit $os $es"; exit 0; fi; '
        'sleep 0.1; i=$((i+1)); done; '
        '[ -d "$D" ] || { echo gone; exit 0; }; '
        'if [ ! -e "$D/rc" ]; then '
        'if [ -s "$D/pid" ]; then read p t < "$D/pid"; '
        'if [ -n "$t" ] && [ "$(_pydantic_ai_start "$p")" != "$t" ]; then '
        '[ -e "$D/rc" ] || { echo dead; exit 0; }; fi; '
        '[ -e "$D/rc" ] || { echo running; exit 0; }; '
        'else [ -e "$D/rc" ] || { echo starting; exit 0; }; fi; fi; '
        'os=$(_size "$D/out"); os=$((os + 0)); '
        'es=$(_size "$D/err"); es=$((es + 0)); '
        f'if [ $((os + es)) -le {_MAX_OUTPUT_BYTES} ]; then '
        'if [ "$os" -gt 0 ]; then rm -f -- "$D/out.cap" && '
        '(set -C; [ ! -L "$D/out" ] && [ -f "$D/out" ] && head -c "$os" "$D/out" > "$D/out.cap") || exit 1; fi; '
        'if [ "$es" -gt 0 ]; then rm -f -- "$D/err.cap" && '
        '(set -C; [ ! -L "$D/err" ] && [ -f "$D/err" ] && head -c "$es" "$D/err" > "$D/err.cap") || exit 1; fi; fi; '
        'echo "done $(head -c 32 "$D/rc") $os $es"'
    )
    sandbox, result = await _run_repeatable(
        session,
        sandbox,
        lambda s: session.exec(s, script),
        stopped_message=(
            'The Azure Container Apps sandbox {sandbox_id!r} stopped while the command was running; '
            'its outcome is unknown.'
        ),
    )
    if result.exit_code != 0:
        raise WorkspaceError(
            f'Could not snapshot command output in Azure Container Apps sandbox {sandbox.sandbox_id!r}: '
            f'{result.stderr.strip()}'
        )
    line = result.stdout.strip()
    if line in ('running', 'starting'):
        return sandbox, line
    if line == 'gone':
        raise WorkspaceError(
            f'The command in Azure Container Apps sandbox {sandbox.sandbox_id!r} removed {directory!r}, where its '
            'output was being kept, so its result is lost.'
        )
    if line == 'dead':
        raise WorkspaceError(
            f'The command in Azure Container Apps sandbox {sandbox.sandbox_id!r} ended without recording an exit '
            'status (the sandbox may have suspended to disk or the process was killed).'
        )
    if line.startswith(('done ', 'limit ')):
        return sandbox, line
    raise WorkspaceError(f'Unexpected answer while waiting for the command: {result.stdout[:200]!r}')


async def _raise_output_limit(session: SandboxSession, sandbox: SandboxClient, directory: str) -> NoReturn:
    """Stop any runaway output preview errors from replacing `WorkspaceOutputLimitError`."""
    preview_cmd = (
        f'D={shlex.quote(directory)}; head -c {_OUTPUT_PREVIEW_BYTES} "$D/out" 2>/dev/null | base64 | tr -d "\\n"; '
        f'echo; head -c {_OUTPUT_PREVIEW_BYTES} "$D/err" 2>/dev/null | base64 | tr -d "\\n"; echo'
    )
    try:
        _, previews = await _run_repeatable(
            session,
            sandbox,
            lambda s: session.exec(s, preview_cmd),
            stopped_message='The Azure Container Apps sandbox {sandbox_id!r} stopped before preview could be read.',
        )
        stdout, stderr = _decode_tails(previews.stdout)
    except Exception:
        stdout, stderr = '', ''
    raise WorkspaceOutputLimitError(
        'Azure Container Apps command output exceeded the 10 MiB limit; redirect it to a file and read part '
        'of it instead',
        limit=_MAX_OUTPUT_BYTES,
        stdout=stdout,
        stderr=stderr,
    )


async def _read_capture(
    session: SandboxSession, sandbox: SandboxClient, path: str, expected_size: int
) -> tuple[SandboxClient, bytes]:
    """Read a capture file in bounded chunks after verifying inside the sandbox that it is a regular file of exact size."""
    quoted = shlex.quote(path)
    chunks: list[bytes] = []
    offset = 0
    while offset < expected_size:
        chunk_size = min(_CAPTURE_CHUNK_BYTES, expected_size - offset)
        script = (
            f'p={quoted}; [ ! -L "$p" ] && [ -f "$p" ] || {{ echo "not a regular file" >&2; exit 21; }}; '
            f'sz=$(wc -c < "$p"); sz=$((sz + 0)); '
            f'[ "$sz" -eq {expected_size} ] || {{ echo "size changed: $sz" >&2; exit 22; }}; '
            f'tail -c +{offset + 1} "$p" | head -c {chunk_size} | base64 | tr -d "\\n"'
        )
        sandbox, result = await _run_repeatable(
            session,
            sandbox,
            lambda s, cmd=script: session.exec(s, cmd),
            stopped_message=(
                'The Azure Container Apps sandbox {sandbox_id!r} stopped before command output could be read.'
            ),
        )
        if result.exit_code != 0:
            raise WorkspaceError(
                f'Could not read command output in Azure Container Apps sandbox {sandbox.sandbox_id!r}: '
                f'{result.stderr.strip()}'
            )
        try:
            chunk = base64.b64decode(result.stdout.strip(), validate=True)
        except ValueError as error:
            raise WorkspaceError(
                f'Could not decode command output in Azure Container Apps sandbox {sandbox.sandbox_id!r}.'
            ) from error
        if len(chunk) != chunk_size:
            raise WorkspaceError(
                f'Command output download was incomplete in Azure Container Apps sandbox {sandbox.sandbox_id!r}: '
                f'expected {chunk_size} bytes, got {len(chunk)}.'
            )
        chunks.append(chunk)
        offset += len(chunk)
    return sandbox, b''.join(chunks)


async def _read_result(session: SandboxSession, sandbox: SandboxClient, directory: str, status: str) -> CommandResult:
    kind, *fields = status.split()
    if kind == 'limit':
        await _raise_output_limit(session, sandbox, directory)
    try:
        exit_code, out_size, err_size = (int(field) for field in fields)
    except ValueError:
        raise WorkspaceError(f'The command recorded an exit status that is not a number: {status!r}') from None
    if out_size + err_size > _MAX_OUTPUT_BYTES:
        await _raise_output_limit(session, sandbox, directory)
    stdout = b''
    if out_size > 0:
        sandbox, stdout = await _read_capture(session, sandbox, f'{directory}/out.cap', out_size)
    stderr = b''
    if err_size > 0:
        sandbox, stderr = await _read_capture(session, sandbox, f'{directory}/err.cap', err_size)
    return CommandResult(
        exit_code=exit_code,
        stdout=stdout.decode(errors='replace'),
        stderr=stderr.decode(errors='replace'),
    )


async def _poll_until_done(
    session: SandboxSession, sandbox: SandboxClient, directory: str
) -> tuple[SandboxClient, str]:
    startup_deadline = time.monotonic() + _STARTUP_TIMEOUT
    while True:
        sandbox, state = await _wait_once(session, sandbox, directory)
        session.mark_used()
        if state == 'starting':
            if time.monotonic() >= startup_deadline:
                raise WorkspaceError(
                    f'The command in Azure Container Apps sandbox {sandbox.sandbox_id!r} did not publish its process '
                    'identity in time.'
                )
            continue
        if state != 'running':
            return sandbox, state


async def run_command(
    session: SandboxSession,
    command: WorkspaceCommand,
    *,
    shell: bool,
    base_env: Mapping[str, str],
    env: Mapping[str, str] | None,
    timeout: float | None,
) -> CommandResult:
    """Run a command detached in the canonical working directory, poll until exit, and SIGKILL on timeout/cancel."""
    check_timeout(timeout)
    if isinstance(command, str) and '\x00' in command:
        raise ValueError('command must not contain NUL bytes')
    argv = command_argv(command, shell)
    check_env(env)
    cwd = await session.working_dir()
    sandbox = await session.acquire()
    directory = f'/tmp/pydantic-ai-{uuid.uuid4().hex}'
    launch = _launch_script(directory, _runner_script(argv, shell=shell, env={**base_env, **(env or {})}, cwd=cwd), cwd)

    partial = ('', '')
    started = False
    stopped = False

    async def stop() -> None:
        nonlocal partial, stopped
        stopped = True
        # Keep `$D/stop` in place when the launch was never confirmed so a late-arriving launch is fenced.
        result = await sandbox.exec(_stop_script(directory, remove=started), read_timeout=_STOP_GRACE, retry_total=0)
        partial = _decode_tails(result.stdout)

    try:
        async with command_deadline(timeout, stop=stop, output=lambda: partial, grace=_STOP_GRACE):
            sandbox = await session.run_with_resume(lambda s: _send_launch(session, s, launch))
            started = True
            sandbox, status = await _poll_until_done(session, sandbox, directory)
            if status.startswith('limit '):
                # Stop the runaway process group before collecting the preview so it stops writing immediately.
                await stop_shielded(
                    lambda: sandbox.exec(
                        _stop_script(directory, remove=False), read_timeout=_STOP_GRACE, retry_total=0
                    ),
                    grace=_STOP_GRACE,
                )
            return await _read_result(session, sandbox, directory, status)
    finally:
        if started and not stopped:
            await stop_shielded(
                lambda: session.exec(sandbox, shlex.join(['rm', '-rf', '--', directory])),
                grace=TEARDOWN_TIMEOUT,
            )
