"""Tests for the shipped minimal `LocalWorkspaceBackend` implementation of the workspace protocol."""

from __future__ import annotations

import asyncio
import errno
import math
import os
import shlex
import shutil
import signal
import stat
import threading
from asyncio import base_subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any

import anyio
import anyio.abc
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai._utils import abandon_threads_on_cancel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
    _host as host_module,  # pyright: ignore[reportPrivateUsage]
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='LocalWorkspaceBackend tests drive POSIX shell commands'),
]


async def _process_running(pid: int) -> bool:
    result = await anyio.run_process(['ps', '-o', 'stat=', '-p', str(pid)], check=False)
    state = result.stdout.strip()
    return bool(state) and not state.startswith(b'Z')


async def _assert_process_gone(pid: int) -> None:
    with anyio.move_on_after(30):
        while await _process_running(pid):
            await anyio.sleep(0.01)  # pragma: lax no cover - depends on how fast the process dies
        return
    with suppress(ProcessLookupError):  # pragma: no cover - defensive cleanup before failing
        os.kill(pid, signal.SIGKILL)
    pytest.fail(f'process {pid} survived workspace cleanup')  # pragma: no cover


def _background_sleep_command(pid_file: Path) -> str:
    return f'sleep 3600 & echo $! > {shlex.quote(str(pid_file))}'


def _record_spawned_pids(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the PID of every process the backend spawns, without waiting for the command to report it."""
    pids: list[int] = []
    real_open_process = anyio.open_process

    async def recording_spawn(*args: Any, **kwargs: Any) -> anyio.abc.Process:
        process = await real_open_process(*args, **kwargs)
        pids.append(process.pid)
        return process

    monkeypatch.setattr(anyio, 'open_process', recording_spawn)
    return pids


async def _wait_for_pid_file(pid_file: Path) -> None:
    with anyio.fail_after(30):
        while not (pid_file.exists() and pid_file.read_text(encoding='ascii').strip()):
            await anyio.sleep(0.01)


def test_non_posix_platforms_are_rejected_at_construction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(os, 'name', 'nt')
    with pytest.raises(NotImplementedError, match='only supports POSIX'):
        LocalWorkspaceBackend(tmp_path)


def test_ref_normalizes_dot_segments_without_resolving_symlinks(tmp_path: Path) -> None:
    (tmp_path / 'actual').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'actual')
    spelled = tmp_path / 'link' / '.' / 'folder' / '..'
    ref = LocalWorkspaceBackend(spelled).ref
    assert ref == WorkspaceRef(provider='local', id=str(tmp_path / 'link'))
    assert ref != LocalWorkspaceBackend(tmp_path / 'actual').ref


async def test_ref_names_the_configured_working_dir_without_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The ref is the `~`-expanded spelling the backend was given, available before any operation.

    Symlinks are not resolved for it, unlike `working_dir()`, because reading a ref does no I/O.
    """
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'target').mkdir()
    (tmp_path / 'link').symlink_to(tmp_path / 'target')

    workspace = LocalWorkspaceBackend('~/link/')

    assert workspace.ref == WorkspaceRef(provider='local', id=f'{tmp_path}/link')
    assert await workspace.working_dir() == str((tmp_path / 'target').resolve())
    assert workspace.ref == WorkspaceRef(provider='local', id=f'{tmp_path}/link')


async def test_missing_working_dir_is_unavailable_until_it_exists(tmp_path: Path):
    """The directory is the environment: the ref names it up front, and the first operation checks it is there."""
    workspace = LocalWorkspaceBackend(tmp_path / 'missing')

    assert workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path / 'missing'))
    with pytest.raises(WorkspaceUnavailableError, match='does not exist'):
        await workspace.working_dir()
    with pytest.raises(WorkspaceUnavailableError, match='does not exist'):
        await workspace.run(['pwd'])
    (tmp_path / 'missing').write_text('a file, not a directory')
    with pytest.raises(WorkspaceUnavailableError, match='does not exist'):
        await workspace.working_dir()

    # Nothing was cached by the failed checks, so a directory created afterwards is picked up.
    (tmp_path / 'missing').unlink()
    (tmp_path / 'missing').mkdir()
    assert await workspace.working_dir() == str((tmp_path / 'missing').resolve())


async def test_relative_filesystem_paths_are_rejected(tmp_path: Path):
    """A relative path would resolve against the host process's working directory rather than the
    workspace's, so the backend rejects it instead of silently depending on ambient state."""
    with pytest.raises(ValueError, match='absolute'):
        await LocalWorkspaceBackend(tmp_path).write_bytes('relative.txt', b'data')


async def test_relative_working_dir_resolves_against_the_directory_at_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    workspace = LocalWorkspaceBackend('.')
    monkeypatch.chdir('/')

    assert workspace.ref == WorkspaceRef(provider='local', id=str(tmp_path))


@pytest.mark.parametrize(
    ('working_dir', 'expected'), [('~', ''), ('~/project', 'project'), (Path('~/project'), 'project')]
)
async def test_working_dir_expands_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, working_dir: str | Path, expected: str
):
    """A leading `~` names the user's home directory, which is absolute once expanded."""
    monkeypatch.setenv('HOME', str(tmp_path))
    (tmp_path / 'project').mkdir()

    workspace = LocalWorkspaceBackend(working_dir)

    assert await workspace.working_dir() == str((tmp_path / expected).resolve())
    result = await workspace.run(['pwd'])
    assert result.stdout.rstrip('\n') == await workspace.working_dir()


async def test_reading_a_directory_closes_its_descriptor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    opened: list[int] = []
    real_open = os.open

    def recording_open(*args: Any, **kwargs: Any) -> int:
        opened.append(real_open(*args, **kwargs))
        return opened[-1]

    monkeypatch.setattr(os, 'open', recording_open)
    with pytest.raises(IsADirectoryError):
        await LocalWorkspaceBackend(tmp_path).read_bytes(str(tmp_path))
    [fd] = opened
    with pytest.raises(OSError):
        os.fstat(fd)


async def test_a_program_that_cannot_run_is_a_result_like_in_sh(tmp_path: Path):
    workspace = LocalWorkspaceBackend(tmp_path)
    missing = str(tmp_path / 'missing-binary')
    (tmp_path / 'script.sh').write_text('#!/bin/sh\n')
    not_executable = str(tmp_path / 'script.sh')

    assert await workspace.run([missing]) == CommandResult(
        exit_code=127, stdout='', stderr=f'{missing}: command not found\n'
    )
    assert await workspace.run([not_executable]) == CommandResult(
        exit_code=126, stdout='', stderr=f'{not_executable}: Permission denied\n'
    )
    # An unenterable working directory is not the program failing to run, so it still raises.
    locked = tmp_path / 'locked'
    locked.mkdir(mode=0o600)
    try:
        with pytest.raises(PermissionError):
            await LocalWorkspaceBackend(locked).run(['true'])
    finally:
        locked.chmod(0o700)


async def test_timeout_kills_the_whole_process_group_and_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    pids = _record_spawned_pids(monkeypatch)
    with pytest.raises(WorkspaceTimeoutError, match=r'after 0\.5s and was killed') as exc_info:
        # `exec` makes the shell's own PID the sleeping direct child, so the timeout applies to
        # a command that has not completed rather than to a descendant holding a pipe open.
        await workspace.run('exec sleep 3600', shell=True, timeout=0.5)

    assert isinstance(exc_info.value, TimeoutError)

    [pid] = pids
    await _assert_process_gone(pid)


async def test_output_limit_preserves_the_start_of_both_streams(tmp_path: Path):
    workspace = LocalWorkspaceBackend(tmp_path)
    with pytest.raises(WorkspaceOutputLimitError, match='10 MiB') as exc_info:
        await workspace.run("printf 'out-first\\n'; printf 'err-first\\n' >&2; yes x", shell=True)
    assert exc_info.value.limit == 10 * 1024 * 1024
    assert exc_info.value.stdout.startswith('out-first\n')
    assert exc_info.value.stderr.startswith('err-first\n')


async def test_output_over_safety_cap_kills_the_process_group(tmp_path: Path):
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid'
    with pytest.raises(WorkspaceError, match=r'10 MiB.*redirect.*file'):
        await workspace.run(
            f"echo $$ > {shlex.quote(str(pid_file))}; exec sh -c 'yes x & yes y >&2 & wait'",
            shell=True,
        )

    await _assert_process_gone(int(pid_file.read_text()))


@pytest.mark.parametrize('force_pipe_bound_wait', [False, True], ids=['installed_anyio', 'anyio_before_4_15'])
async def test_background_child_holding_a_pipe_returns_after_the_drain_grace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_pipe_bound_wait: bool
):
    """`run()` returns when the command exits even though a background child still holds stdout.

    Before anyio 4.15.0, `Process.wait()` on asyncio also waited for the pipes to close (anyio#1174),
    so `LocalWorkspaceBackend` has a fallback for those versions. Forcing its version gate on runs
    that fallback on whatever anyio is installed; the other case is the installed version's own path.
    """
    if force_pipe_bound_wait:
        monkeypatch.setattr(host_module, '_ANYIO_WAITS_FOR_PIPES', True)
    monkeypatch.setattr(host_module, '_OUTPUT_DRAIN_GRACE', 0.05)
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid'
    child_pid_file = tmp_path / 'child-pid'
    command = f'echo $$ > {shlex.quote(str(pid_file))}; sleep 3600 & echo $! > {shlex.quote(str(child_pid_file))}; echo started'
    result = await workspace.run(command, shell=True, timeout=10)

    assert (result.exit_code, result.stdout) == (0, 'started\n')
    await _assert_process_gone(int(pid_file.read_text()))
    child_pid = int(child_pid_file.read_text())
    try:
        assert await _process_running(child_pid)
    finally:
        with suppress(ProcessLookupError):
            os.kill(child_pid, signal.SIGKILL)
    await _assert_process_gone(child_pid)


async def test_anyio_4_15_wait_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """With the version gate off, `run()` uses anyio's own `wait()` and `aclose()`, whatever anyio is installed.

    No background child here: on anyio before 4.15 that path waits for the pipes to close.
    """
    monkeypatch.setattr(host_module, '_ANYIO_WAITS_FOR_PIPES', False)
    result = await LocalWorkspaceBackend(tmp_path).run(['echo', 'done'], timeout=10)
    assert (result.exit_code, result.stdout) == (0, 'done\n')


async def test_cancellation_kills_the_whole_process_group(tmp_path: Path):
    """The kill guarantee is not timeout-only: cancelling the awaiting task (an outer
    `asyncio.wait_for`, a durable runner aborting, a user breaking out of `iter()`) must
    also tear down the process group instead of leaking it."""
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid file'
    task = asyncio.create_task(workspace.run(_background_sleep_command(pid_file), shell=True))
    await _wait_for_pid_file(pid_file)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _assert_process_gone(int(pid_file.read_text()))


async def test_cancellation_during_spawn_still_kills_the_process_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid'
    release = asyncio.Event()
    real_open_process = anyio.open_process

    async def held_spawn(*args: Any, **kwargs: Any) -> anyio.abc.Process:
        process = await real_open_process(*args, **kwargs)
        await release.wait()
        return process

    monkeypatch.setattr(anyio, 'open_process', held_spawn)
    task = asyncio.create_task(workspace.run(_background_sleep_command(pid_file), shell=True))
    await _wait_for_pid_file(pid_file)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _assert_process_gone(int(pid_file.read_text()))


async def test_timeout_during_spawn_still_kills_the_process_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid'
    release = asyncio.Event()
    real_open_process = anyio.open_process

    async def held_spawn(*args: Any, **kwargs: Any) -> anyio.abc.Process:
        process = await real_open_process(*args, **kwargs)
        # Simulate a spawn that acknowledges a created process after its deadline.
        await release.wait()
        return process

    monkeypatch.setattr(anyio, 'open_process', held_spawn)
    timeout = 0.05
    task = asyncio.create_task(
        workspace.run(f'echo $$ > {shlex.quote(str(pid_file))}; exec sleep 3600', shell=True, timeout=timeout)
    )
    try:
        await _wait_for_pid_file(pid_file)
        await anyio.sleep(timeout)
        release.set()
        with pytest.raises(WorkspaceTimeoutError, match='during startup'):
            await task
    finally:
        release.set()
        # Cancelling a finished task is a no-op, and `asyncio.wait` never re-raises its outcome.
        task.cancel()
        await asyncio.wait([task])

    await _assert_process_gone(int(pid_file.read_text()))


@pytest.mark.parametrize('mode', ['deadline', 'cancel'])
async def test_stalled_spawn_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str):
    entered = anyio.Event()
    cancelled = anyio.Event()

    async def stalled_spawn(*args: Any, **kwargs: Any) -> anyio.abc.Process:
        entered.set()
        try:
            await anyio.sleep_forever()
        finally:
            cancelled.set()
        raise AssertionError('unreachable')  # pragma: no cover

    monkeypatch.setattr(anyio, 'open_process', stalled_spawn)
    # At least the command timeout below, so the deadline has passed when the grace expires.
    monkeypatch.setattr(host_module, '_SPAWN_GRACE', 0.1)
    workspace = LocalWorkspaceBackend(tmp_path)
    async with anyio.create_task_group() as tg:

        async def run() -> None:
            if mode == 'deadline':
                with pytest.raises(WorkspaceTimeoutError, match='during startup'):
                    await workspace.run(['true'], timeout=0.05)
            else:
                with pytest.raises(anyio.get_cancelled_exc_class()):
                    await workspace.run(['true'])

        tg.start_soon(run)
        await entered.wait()
        if mode == 'cancel':
            tg.cancel_scope.cancel()
        with anyio.fail_after(30, shield=True):
            await cancelled.wait()


async def test_stalled_reap_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    real_close = workspace._close  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(host_module, '_REAP_GRACE', 0.05)
    entered = anyio.Event()

    async def timed_out_after_spawn(
        _process: anyio.abc.Process,
        _stdout_buffer: bytearray,
        _stderr_buffer: bytearray,
        _absolute_deadline: float | None,
    ) -> int:
        raise TimeoutError

    async def stalled_close(process: anyio.abc.Process) -> None:
        entered.set()
        try:
            await anyio.sleep_forever()
        finally:
            # The fake stalls only the first close; release real OS resources after cancellation.
            with anyio.move_on_after(30, shield=True):
                await real_close(process)

    monkeypatch.setattr(workspace, '_close', stalled_close)
    monkeypatch.setattr(workspace, '_wait_and_collect_output', timed_out_after_spawn)
    with anyio.fail_after(30):
        with pytest.raises(WorkspaceTimeoutError):
            await workspace.run(['true'], timeout=30)
    assert entered.is_set()


async def test_stalled_reap_without_a_timeout_is_not_a_command_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    real_close = workspace._close  # pyright: ignore[reportPrivateUsage]
    monkeypatch.setattr(host_module, '_REAP_GRACE', 0.05)
    calls = 0

    async def stalled_close(process: anyio.abc.Process) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:  # stall only the first close; the cleanup close reaps for real
            await anyio.sleep_forever()
        await real_close(process)

    monkeypatch.setattr(workspace, '_close', stalled_close)
    with anyio.fail_after(30):
        with pytest.raises(TimeoutError, match='grace period') as exc_info:
            await workspace.run(['true'])
    assert not isinstance(exc_info.value, WorkspaceTimeoutError)


async def test_failing_spawn_after_cancellation_raises_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    workspace = LocalWorkspaceBackend(tmp_path)
    started = asyncio.Event()
    release = asyncio.Event()

    async def failing_spawn(*args: Any, **kwargs: Any) -> anyio.abc.Process:
        started.set()
        await release.wait()
        raise OSError('spawn failed')

    monkeypatch.setattr(anyio, 'open_process', failing_spawn)
    task = asyncio.create_task(workspace.run('true', shell=True))
    await started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(OSError, match='spawn failed'):
        await task


async def test_timeout_while_connecting_pipes_kills_the_process_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A deadline that passes while asyncio is still connecting the new process's pipes lets the spawn
    finish, then kills the process group; interrupting it would leave the pipes open and the group alive."""
    workspace = LocalWorkspaceBackend(tmp_path)
    pid_file = tmp_path / 'pid'
    timeout = 0.05
    real_connect_pipes = base_subprocess.BaseSubprocessTransport._connect_pipes

    async def late_connect_pipes(
        transport: base_subprocess.BaseSubprocessTransport, waiter: asyncio.Future[None] | None
    ) -> None:
        await _wait_for_pid_file(pid_file)
        await anyio.sleep(timeout)
        await real_connect_pipes(transport, waiter)

    monkeypatch.setattr(base_subprocess.BaseSubprocessTransport, '_connect_pipes', late_connect_pipes)
    with pytest.raises(WorkspaceTimeoutError, match='during startup'):
        await workspace.run(_background_sleep_command(pid_file), shell=True, timeout=timeout)

    await _assert_process_gone(int(pid_file.read_text()))


async def test_kill_tolerates_an_already_exited_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_killpg = os.killpg
    killed: list[int] = []

    def already_exited(pgid: int, sig: int) -> None:
        real_killpg(pgid, sig)
        killed.append(pgid)
        raise ProcessLookupError

    monkeypatch.setattr(os, 'killpg', already_exited)
    with pytest.raises(WorkspaceTimeoutError):
        await LocalWorkspaceBackend(tmp_path).run(['sh', '-c', 'sleep 3600'], timeout=0.05)
    assert len(killed) == 1


async def test_commands_inherit_only_path_home_and_locale_from_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv('LOCAL_WORKSPACE_HOST_SECRET', 'do-not-pass')
    monkeypatch.setenv('PATH', '/host/bin:/usr/bin')
    monkeypatch.setenv('HOME', '/host/home')
    for name in ('LANG', 'LC_ALL', 'LC_CTYPE'):
        monkeypatch.setenv(name, 'C.UTF-8')
    workspace = LocalWorkspaceBackend(tmp_path, env={'SHARED': 'backend', 'HOME': 'backend'})

    result = await workspace.run(['/usr/bin/env'], env={'SHARED': 'call'})

    child_environment = dict(line.split('=', 1) for line in result.stdout.splitlines())
    assert child_environment == {
        'PATH': '/host/bin:/usr/bin',
        'HOME': 'backend',
        'SHARED': 'call',
        'LANG': 'C.UTF-8',
        'LC_ALL': 'C.UTF-8',
        'LC_CTYPE': 'C.UTF-8',
    }


async def test_local_workspace_inherits_utf8_locale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ('LANG', 'LC_ALL', 'LC_CTYPE'):
        monkeypatch.setenv(name, 'en_US.UTF-8')
    workspace = LocalWorkspaceBackend(tmp_path)
    result = await workspace.run(['sh', '-c', 'printf "%s:%s:%s" "$LANG" "$LC_ALL" "$LC_CTYPE"'])
    assert result.stdout == 'en_US.UTF-8:en_US.UTF-8:en_US.UTF-8'


async def test_symlinked_working_dir_with_dotdot_keeps_one_environment(tmp_path: Path):
    """A working directory spelled through `symlink/..` must not split `run()` and `fs` into two directories.

    The kernel resolves the symlink *before* applying `..` (landing in the link target's
    parent), while lexical normalization deletes the `link` segment as text (landing in the
    spelling's parent) — two different directories. Canonicalizing the working directory is
    what keeps the protocol's one-environment contract: a file written by a command is visible
    to `fs` reads of the same relative path.
    """
    data = tmp_path / 'data'
    data.mkdir()
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / 'link').symlink_to(data)

    workspace = Workspace(LocalWorkspaceBackend(repo / 'link' / '..'))
    working_dir = await workspace.working_dir()
    assert working_dir == str(tmp_path)  # where `chdir` actually lands, canonically spelled

    result = await workspace.run(['sh', '-c', 'echo hello > from_run.txt'])
    assert result.exit_code == 0
    assert await workspace.read_text('from_run.txt') == 'hello\n'


async def test_timeout_with_denied_group_kill_still_raises_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The timeout contract promises a `WorkspaceTimeoutError` even when a hardened host denies the
    group kill: the denial rides along as the cause, and the direct child is still killed."""
    workspace = LocalWorkspaceBackend(tmp_path)
    pids = _record_spawned_pids(monkeypatch)

    def deny_killpg(pgid: int, sig: int) -> None:
        raise PermissionError('signal denied')

    monkeypatch.setattr(os, 'killpg', deny_killpg)
    with pytest.raises(WorkspaceTimeoutError, match='denied') as exc_info:
        # `exec` makes the shell's own PID the sleeping direct child.
        await workspace.run('exec sleep 3600', shell=True, timeout=0.5)
    assert isinstance(exc_info.value.__cause__, PermissionError)
    [pid] = pids
    await _assert_process_gone(pid)


async def test_timeout_with_denied_group_and_child_kill_still_raises_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When nothing may signal the command, the timeout still raises `WorkspaceTimeoutError` with the
    partial output, and `run` returns without waiting for an exit it cannot force."""
    workspace = LocalWorkspaceBackend(tmp_path)
    pids = _record_spawned_pids(monkeypatch)
    real_killpg = os.killpg

    def deny_signal(pid: int, sig: int) -> None:
        raise PermissionError('signal denied')

    monkeypatch.setattr(os, 'killpg', deny_signal)
    monkeypatch.setattr(os, 'kill', deny_signal)
    with pytest.raises(WorkspaceTimeoutError, match='may still be running') as exc_info:
        # `exec` makes the shell's own PID the sleeping direct child.
        await workspace.run('echo partial; exec sleep 10', shell=True, timeout=0.5)
    assert exc_info.value.stdout == 'partial\n'
    cause = exc_info.value.__cause__
    assert isinstance(cause, PermissionError)
    assert isinstance(cause.__context__, PermissionError)
    [pid] = pids
    assert await _process_running(pid)
    real_killpg(pid, signal.SIGKILL)
    await _assert_process_gone(pid)


@pytest.mark.parametrize('timeout', [-1, 0, math.nan, math.inf, '5'])
async def test_local_rejects_invalid_command_timeout(tmp_path: Path, timeout: Any):
    with pytest.raises(ValueError, match='timeout must be a positive finite number or None'):
        await LocalWorkspaceBackend(tmp_path).run(['true'], timeout=timeout)


async def test_signal_killed_command_reports_shell_exit_code(tmp_path: Path):
    result = await LocalWorkspaceBackend(tmp_path).run('kill -9 $$', shell=True)
    assert result.exit_code == 137


async def test_removed_workspace_cannot_be_recreated_or_removed(tmp_path: Path):
    root = tmp_path / 'workspace'
    root.mkdir()
    workspace = Workspace(LocalWorkspaceBackend(root))
    await workspace.working_dir()
    root.rmdir()
    with pytest.raises(WorkspaceUnavailableError):
        await workspace.run(['pwd'])
    with pytest.raises(WorkspaceUnavailableError):
        await workspace.write_bytes('sub/file', b'x')
    with pytest.raises(WorkspaceUnavailableError):
        await workspace.make_dir('sub')
    assert not root.exists()

    root.mkdir()
    (root / 'file').write_bytes(b'safe')
    with pytest.raises(ValueError, match='workspace root'):
        await workspace.remove('.')
    with pytest.raises(ValueError, match='workspace root'):
        await workspace.remove(str(tmp_path))
    assert (root / 'file').read_bytes() == b'safe'


async def test_list_dir_symlink_sizes_match_stat(tmp_path: Path):
    """A symlinked file reports its target's size (as `stat` does); a broken symlink
    doesn't fail the listing, it just has no size."""
    workspace = LocalWorkspaceBackend(tmp_path)
    (tmp_path / 'target.txt').write_text('12345')
    (tmp_path / 'link.txt').symlink_to(tmp_path / 'target.txt')
    (tmp_path / 'broken.txt').symlink_to(tmp_path / 'missing.txt')

    entries = {entry.name: entry for entry in await workspace.list_dir(str(tmp_path))}
    assert entries['link.txt'].size == 5
    assert entries['link.txt'].size == (await workspace.stat(str(tmp_path / 'link.txt'))).size
    assert entries['broken.txt'].size is None


async def test_agent_run_end_to_end(tmp_path: Path):
    def model_func(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart('execute', {'command': 'echo $((6*7))'})])
        return ModelResponse(parts=[TextPart('done')])

    agent: Agent = Agent(FunctionModel(model_func))
    outputs: list[str] = []

    @agent.tool
    async def execute(ctx: RunContext[Any], command: str) -> str:
        result = await ctx.workspace.run(command, shell=True, timeout=30)
        outputs.append(result.stdout)
        return result.stdout

    workspace = LocalWorkspaceBackend(tmp_path)
    result = await agent.run('compute 6*7 in the workspace', workspace=workspace)

    assert result.output == 'done'
    assert outputs == ['42\n']


async def test_deleted_local_environment_rejects_every_operation(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    workspace = Workspace(LocalWorkspaceBackend(root))
    await workspace.working_dir()
    root.rmdir()
    for operation in (
        lambda: workspace.working_dir(),
        lambda: workspace.read_bytes('file'),
        lambda: workspace.write_bytes('file', b'x'),
        lambda: workspace.stat('file'),
        lambda: workspace.list_dir('.'),
        lambda: workspace.make_dir('sub'),
        lambda: workspace.remove('file'),
        lambda: workspace.exists('file'),
        lambda: workspace.realpath('file'),
        lambda: workspace.run(['pwd']),
    ):
        with pytest.raises(WorkspaceUnavailableError):
            await operation()
    assert not root.exists()


async def test_remove_refuses_the_root_by_identity_when_resolve_keeps_the_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a case-insensitive filesystem `Path.resolve` keeps the spelling it is given, so `<base>/WS` names a root at
    `<base>/ws` without resolving to it (#17416).

    CI runs on case-sensitive filesystems, so a symlinked parent stands in for the other spelling, with `resolve`
    keeping it as macOS does for a differently-cased path.
    """
    root = tmp_path / 'ws'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    other_spelling = tmp_path / 'other'
    other_spelling.symlink_to(tmp_path, target_is_directory=True)
    backend = LocalWorkspaceBackend(root)
    await backend.working_dir()

    def keep_spelling(self: Path, strict: bool = False) -> Path:
        return self.absolute()

    monkeypatch.setattr(Path, 'resolve', keep_spelling)
    assert (other_spelling / 'ws').resolve() == other_spelling / 'ws'
    for path in (other_spelling / 'ws', other_spelling / 'ws' / '..'):
        with pytest.raises(ValueError, match='workspace root'):
            await backend.remove(str(path))
    assert (root / 'safe').read_bytes() == b'safe'
    with pytest.raises(FileNotFoundError):
        await backend.remove(str(root / 'missing'))


async def test_first_local_remove_refuses_canonical_root(tmp_path: Path) -> None:
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'safe').write_bytes(b'safe')
    link = tmp_path / 'alias'
    link.symlink_to(root, target_is_directory=True)
    workspace = Workspace(LocalWorkspaceBackend(link))
    with pytest.raises(ValueError, match='workspace root'):
        await workspace.remove(str(root))
    assert (root / 'safe').read_bytes() == b'safe'


async def test_missing_alias_can_attach_after_directory_is_created(tmp_path: Path) -> None:
    alias = tmp_path / 'alias'
    backend = LocalWorkspaceBackend(alias)
    with pytest.raises(WorkspaceUnavailableError):
        await backend.working_dir()
    target = tmp_path / 'target'
    target.mkdir()
    alias.symlink_to(target, target_is_directory=True)
    assert await backend.working_dir() == str(target.resolve())


@pytest.mark.parametrize('second', ['write', 'read'])
async def test_parallel_access_to_one_file_waits_for_an_in_progress_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: str
):
    """Parallel tool calls on one file must not tear it: a write truncates in place from a worker thread."""
    (tmp_path / 'real.txt').write_bytes(b'old')
    (tmp_path / 'alias.txt').symlink_to(tmp_path / 'real.txt')
    backend = LocalWorkspaceBackend(tmp_path)
    entered: list[bytes] = []
    first_entered = threading.Event()
    release = threading.Event()
    real_write_bytes = Path.write_bytes

    def blocking_write_bytes(self: Path, data: bytes) -> int:
        entered.append(data)
        if len(entered) == 1:
            first_entered.set()
            release.wait(READINESS_WAIT_TIMEOUT)
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, 'write_bytes', blocking_write_bytes)
    read: list[bytes] = []

    async def second_access() -> None:
        # Through a symlink: the lock is keyed by the real path, not the spelling.
        if second == 'write':
            await backend.write_bytes(str(tmp_path / 'alias.txt'), b'second')
        else:
            read.append(await backend.read_bytes(str(tmp_path / 'alias.txt')))

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        async with anyio.create_task_group() as tg:
            tg.start_soon(backend.write_bytes, str(tmp_path / 'real.txt'), b'first')
            await anyio.to_thread.run_sync(first_entered.wait)
            tg.start_soon(second_access)
            [lock] = backend._file_locks.values()  # pyright: ignore[reportPrivateUsage]
            while lock.users < 2:
                await anyio.sleep(0.001)
            # The second call is queued on the lock and has not touched the file.
            assert entered == [b'first']
            assert read == []
            release.set()

    if second == 'write':
        assert entered == [b'first', b'second']
        assert (tmp_path / 'real.txt').read_bytes() == b'second'
    else:
        assert read == [b'first']
    assert backend._file_locks == {}  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize('first_outcome', ['writes', 'fails'])
@pytest.mark.parametrize('second', ['write', 'read'])
@pytest.mark.parametrize('abandoned_by', ['timeout', 'executor'])
async def test_a_file_stays_locked_until_an_abandoned_write_thread_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, abandoned_by: str, second: str, first_outcome: str
):
    """A cancelled write returns at once, but its thread runs on: the next call on the file waits for that thread."""
    target = tmp_path / 'file.txt'
    target.write_bytes(b'old')
    backend = LocalWorkspaceBackend(tmp_path)
    entered, first_entered, release = _block_first_write(monkeypatch, fails=first_outcome == 'fails')
    [waiting] = _observe_waits_for_abandoned_threads(monkeypatch, 1)
    read: list[bytes] = []

    async def second_access() -> None:
        if second == 'write':
            await backend.write_bytes(str(target), b'second')
        else:
            read.append(await backend.read_bytes(str(target)))

    with ExitStack() as stack:
        if abandoned_by == 'timeout':
            # What tool and hook timeouts set around the call.
            stack.enter_context(abandon_threads_on_cancel())
        else:
            stack.enter_context(Agent.using_thread_executor(stack.enter_context(ThreadPoolExecutor())))
        # Unblocks the first write before the pool shuts down, should the test fail before it does.
        stack.callback(release.set)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            async with anyio.create_task_group() as tg:
                tg.start_soon(backend.write_bytes, str(target), b'first')
                assert await anyio.to_thread.run_sync(first_entered.wait, READINESS_WAIT_TIMEOUT)
                tg.cancel_scope.cancel()
            # The cancelled call returned while its thread is still blocked, and the file's lock entry outlives it.
            assert not release.is_set()
            [lock] = backend._file_locks.values()  # pyright: ignore[reportPrivateUsage]
            assert lock.unfinished is not None and not lock.unfinished.is_set()
            async with anyio.create_task_group() as tg:
                tg.start_soon(second_access)
                await waiting.wait()
                # The second call holds the lock and waits for the first thread, without touching the file.
                assert entered == [b'first']
                assert read == []
                release.set()

    first_content = b'first' if first_outcome == 'writes' else b'old'
    if second == 'write':
        assert entered == [b'first', b'second']
        assert target.read_bytes() == b'second'
    else:
        assert read == [first_content]
    assert backend._file_locks == {}  # pyright: ignore[reportPrivateUsage]


async def test_a_call_waiting_for_an_abandoned_thread_can_be_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call queued behind an abandoned write gives up at once when cancelled, and the file stays locked."""
    target = tmp_path / 'file.txt'
    target.write_bytes(b'old')
    backend = LocalWorkspaceBackend(tmp_path)
    entered, first_entered, release = _block_first_write(monkeypatch)
    second_waiting, third_waiting = _observe_waits_for_abandoned_threads(monkeypatch, 2)

    with ExitStack() as stack:
        stack.callback(release.set)
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            with abandon_threads_on_cancel():
                async with anyio.create_task_group() as tg:
                    tg.start_soon(backend.write_bytes, str(target), b'first')
                    assert await anyio.to_thread.run_sync(first_entered.wait, READINESS_WAIT_TIMEOUT)
                    tg.cancel_scope.cancel()
            # Not under `abandon_threads_on_cancel()`: the wait for the first thread must still give up when cancelled.
            async with anyio.create_task_group() as tg:
                tg.start_soon(backend.write_bytes, str(target), b'second')
                await second_waiting.wait()
                tg.cancel_scope.cancel()
            assert not release.is_set()
            [lock] = backend._file_locks.values()  # pyright: ignore[reportPrivateUsage]
            assert lock.unfinished is not None and not lock.unfinished.is_set()
            async with anyio.create_task_group() as tg:
                tg.start_soon(backend.write_bytes, str(target), b'third')
                await third_waiting.wait()
                assert entered == [b'first']
                release.set()

    assert entered == [b'first', b'third']
    assert target.read_bytes() == b'third'
    assert backend._file_locks == {}  # pyright: ignore[reportPrivateUsage]


def _block_first_write(
    monkeypatch: pytest.MonkeyPatch, *, fails: bool = False
) -> tuple[list[bytes], threading.Event, threading.Event]:
    """Hold the first `Path.write_bytes` in its thread until released; return the data written, entered and release."""
    entered: list[bytes] = []
    first_entered = threading.Event()
    release = threading.Event()
    real_write_bytes = Path.write_bytes

    def blocking_write_bytes(self: Path, data: bytes) -> int:
        entered.append(data)
        if len(entered) == 1:
            first_entered.set()
            release.wait(READINESS_WAIT_TIMEOUT)
            if fails:
                raise OSError('disk full')
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, 'write_bytes', blocking_write_bytes)
    return entered, first_entered, release


def _observe_waits_for_abandoned_threads(monkeypatch: pytest.MonkeyPatch, count: int) -> list[anyio.Event]:
    """Events set, in turn, as each of the next `count` calls starts waiting for an abandoned operation's thread."""
    waiting = [anyio.Event() for _ in range(count)]
    real_wait_for = host_module._wait_for  # pyright: ignore[reportPrivateUsage]

    async def observed_wait_for(event: threading.Event) -> None:
        waiting.pop(0).set()
        await real_wait_for(event)

    monkeypatch.setattr(host_module, '_wait_for', observed_wait_for)
    return list(waiting)


def test_a_file_operation_abandoned_before_its_thread_starts_never_runs() -> None:
    """A caller can give up between the thread picking the operation up and running it; the operation is then skipped.

    Tested directly because no call through the backend can stop in that window on purpose: a queued operation that is
    cancelled before a thread takes it is dropped by the executor, so the operation itself never sees the abandonment.
    """
    ran: list[bool] = []
    operation = host_module._FileOperation(lambda: ran.append(True))  # pyright: ignore[reportPrivateUsage]
    assert not operation.abandon()
    with pytest.raises(RuntimeError, match='abandoned before it started'):
        operation()
    assert ran == []


def _tree(root: Path) -> dict[str, str | None]:
    """Every entry under `root`, hidden ones included, with a file's text and `None` for a directory."""
    return {
        path.relative_to(root).as_posix(): path.read_text() if path.is_file() else None
        for path in sorted(root.rglob('*'))
    }


async def test_move_and_copy_keep_a_symlink_a_symlink(tmp_path: Path) -> None:
    (tmp_path / 'target.txt').write_text('t')
    (tmp_path / 'link').symlink_to('target.txt')
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))

    await workspace.copy('link', 'copied')
    await workspace.move('link', 'moved')

    assert [os.readlink(tmp_path / name) for name in ('copied', 'moved')] == ['target.txt', 'target.txt']
    assert not (tmp_path / 'link').is_symlink()


async def test_copy_onto_a_link_to_its_source_takes_one_lock(tmp_path: Path) -> None:
    """Both paths lead to one file, so the backend takes one lock for them, not the same lock twice."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'link').symlink_to('a.txt')
    backend = LocalWorkspaceBackend(tmp_path)

    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        await Workspace(backend).copy('a.txt', 'link')

    assert not (tmp_path / 'link').is_symlink()
    assert _tree(tmp_path) == {'a.txt': 'a', 'link': 'a'}
    assert backend._file_locks == {}  # pyright: ignore[reportPrivateUsage]


def _cross_device_for(monkeypatch: pytest.MonkeyPatch, *sources: Path) -> None:
    """Make `os.replace` from any of `sources` fail as a move across filesystems does."""
    replace = os.replace

    def cross_device(src: str | Path, dst: str | Path) -> None:
        if Path(src) in sources:
            raise OSError(errno.EXDEV, 'Invalid cross-device link')
        replace(src, dst)

    monkeypatch.setattr(os, 'replace', cross_device)


@pytest.mark.parametrize('source', ['a.txt', 'dir'])
async def test_move_across_filesystems_copies_then_removes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')
    _cross_device_for(monkeypatch, tmp_path / source)

    await Workspace(LocalWorkspaceBackend(tmp_path)).move(source, 'moved')

    assert not (tmp_path / source).exists()
    assert (tmp_path / 'moved').exists()


async def test_move_across_filesystems_moves_a_directory_symlink_as_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The link is copied as a link and then unlinked, never followed into `shutil.rmtree`."""
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')
    (tmp_path / 'link').symlink_to('dir', target_is_directory=True)
    _cross_device_for(monkeypatch, tmp_path / 'link')

    await Workspace(LocalWorkspaceBackend(tmp_path)).move('link', 'moved')

    assert os.readlink(tmp_path / 'moved') == 'dir'
    assert not (tmp_path / 'link').is_symlink()
    assert _tree(tmp_path / 'dir') == {'x.txt': 'x'}


async def test_move_across_filesystems_replaces_a_symlink_at_the_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As within one filesystem, a link at `dst` is replaced, never written through to its target."""
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'other.txt').write_text('other')
    (tmp_path / 'link').symlink_to('other.txt')
    _cross_device_for(monkeypatch, tmp_path / 'a.txt')

    await Workspace(LocalWorkspaceBackend(tmp_path)).move('a.txt', 'link')

    assert not (tmp_path / 'link').is_symlink()
    assert _tree(tmp_path) == {'link': 'a', 'other.txt': 'other'}


@pytest.mark.skipif(not hasattr(os, 'mkfifo'), reason='needs FIFOs')
@pytest.mark.parametrize('source', ['fifo', 'dir'])
async def test_copy_refuses_a_file_that_is_not_regular(tmp_path: Path, source: str) -> None:
    """Reading a device or FIFO may never end, so `copy` refuses one, as `read_bytes` does, inside a tree too."""
    os.mkfifo(tmp_path / 'fifo')
    (tmp_path / 'dir').mkdir()
    os.mkfifo(tmp_path / 'dir' / 'fifo')
    before = sorted(path.name for path in tmp_path.iterdir())

    with pytest.raises(OSError, match='not a regular file'):
        await Workspace(LocalWorkspaceBackend(tmp_path)).copy(source, 'copy')

    assert sorted(path.name for path in tmp_path.iterdir()) == before


async def test_backend_move_raises_for_a_missing_source(tmp_path: Path) -> None:
    backend = LocalWorkspaceBackend(tmp_path)

    with pytest.raises(FileNotFoundError):
        await backend.move(str(tmp_path / 'missing.txt'), str(tmp_path / 'b.txt'))


@pytest.mark.parametrize('source', ['file.txt', 'dir'])
async def test_copy_leaves_no_partial_copy_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    (tmp_path / 'file.txt').write_text('f')
    (tmp_path / 'dir').mkdir()
    (tmp_path / 'dir' / 'x.txt').write_text('x')
    before = _tree(tmp_path)

    def refuse(src: str, dst: str) -> None:
        raise PermissionError(errno.EACCES, 'Permission denied', dst)

    monkeypatch.setattr(os, 'replace', refuse)
    with pytest.raises(PermissionError):
        await Workspace(LocalWorkspaceBackend(tmp_path)).copy(source, 'copy')

    assert _tree(tmp_path) == before


@pytest.mark.parametrize('operation', ['copy', 'move across filesystems'])
async def test_a_private_file_is_never_copied_where_others_can_read_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """The copy is written with the umask's mode before the source's is copied, so it's written somewhere private."""
    secret = tmp_path / 'secret.txt'
    secret.write_text('s')
    secret.chmod(0o600)
    if operation != 'copy':
        _cross_device_for(monkeypatch, secret)
    copyfile = shutil.copyfile
    staging_modes: list[int] = []

    def spy(src: Path, dst: Path) -> object:
        staging_modes.append(stat.S_IMODE(Path(dst).parent.stat().st_mode))
        return copyfile(src, dst)

    monkeypatch.setattr(shutil, 'copyfile', spy)
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    await (workspace.copy if operation == 'copy' else workspace.move)('secret.txt', 'out/copied.txt')

    assert staging_modes == [0o700]
    assert stat.S_IMODE((tmp_path / 'out' / 'copied.txt').stat().st_mode) == 0o600
    assert sorted(path.name for path in (tmp_path / 'out').iterdir()) == ['copied.txt']


@pytest.mark.skipif(os.name != 'posix', reason='needs POSIX modes')
@pytest.mark.parametrize('operation', ['copy', 'move across filesystems'])
async def test_a_copy_drops_setuid_and_setgid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str) -> None:
    """As with `cp`, a setuid program copied must not run as this process, which owns the copy."""
    (tmp_path / 'tool').write_text('t')
    (tmp_path / 'tool').chmod(0o6755)
    (tmp_path / 'dir' / 'sub').mkdir(parents=True)
    (tmp_path / 'dir' / 'sub').chmod(0o2755)
    (tmp_path / 'dir' / 'sub' / 'tool').write_text('t')
    (tmp_path / 'dir' / 'sub' / 'tool').chmod(0o7755)
    if stat.S_IMODE((tmp_path / 'tool').stat().st_mode) != 0o6755:
        pytest.skip('the filesystem drops setuid and setgid')
    if operation != 'copy':
        _cross_device_for(monkeypatch, tmp_path / 'tool', tmp_path / 'dir')
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    transfer = workspace.copy if operation == 'copy' else workspace.move

    await transfer('tool', 'tool-copy')
    await transfer('dir', 'dir-copy')

    modes = {
        name: stat.S_IMODE((tmp_path / name).stat().st_mode)
        for name in ('tool-copy', 'dir-copy/sub', 'dir-copy/sub/tool')
    }
    assert modes == {'tool-copy': 0o755, 'dir-copy/sub': 0o755, 'dir-copy/sub/tool': 0o755}


def _other_group() -> int | None:
    """A group of this process other than its own, which it may give its files."""
    return next((group for group in os.getgroups() if group != os.getgid()), None)


@pytest.mark.skipif(os.name != 'posix' or _other_group() is None, reason='needs a second group')
@pytest.mark.parametrize('source', ['a.txt', 'dir'])
async def test_a_move_across_filesystems_keeps_the_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """A copy gets this process's group, which could let another group read a `0640` file once it's moved."""
    group = _other_group()
    assert group is not None
    (tmp_path / 'a.txt').write_text('a')
    (tmp_path / 'dir' / 'sub').mkdir(parents=True)
    (tmp_path / 'dir' / 'sub' / 'x.txt').write_text('x')
    for path in (tmp_path / 'a.txt', tmp_path / 'dir', tmp_path / 'dir' / 'sub', tmp_path / 'dir' / 'sub' / 'x.txt'):
        os.chown(path, -1, group)
    _cross_device_for(monkeypatch, tmp_path / source)

    await Workspace(LocalWorkspaceBackend(tmp_path)).move(source, 'moved')

    moved = tmp_path / 'moved'
    entries = [moved, *moved.rglob('*')]
    assert {entry.lstat().st_gid for entry in entries} == {group}


@pytest.mark.skipif(not hasattr(os, 'chown'), reason='needs POSIX groups')
async def test_a_move_across_filesystems_that_cannot_keep_the_group_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / 'a.txt').write_text('a')
    _cross_device_for(monkeypatch, tmp_path / 'a.txt')
    lstat = Path.lstat
    copied: list[Path] = []

    def other_group(self: Path) -> os.stat_result:
        # The source's group differs from the copy's, as when a file of another group is moved.
        result = lstat(self)
        if self == tmp_path / 'a.txt':
            fields = list(result)
            fields[stat.ST_GID] = result.st_gid + 1
            return os.stat_result(fields)
        return result

    def refuse(path: Path, uid: int, gid: int, *, follow_symlinks: bool = True) -> None:
        copied.append(Path(path))
        raise PermissionError(errno.EPERM, 'Operation not permitted', str(path))

    monkeypatch.setattr(Path, 'lstat', other_group)
    monkeypatch.setattr(os, 'chown', refuse)
    with pytest.raises(PermissionError):
        await Workspace(LocalWorkspaceBackend(tmp_path)).move('a.txt', 'moved.txt')

    assert len(copied) == 1
    assert _tree(tmp_path) == {'a.txt': 'a'}


async def test_a_copied_directory_symlink_stays_a_directory_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows makes a file symlink unless told otherwise, and `target` doesn't exist from where the copy goes."""
    (tmp_path / 'target').mkdir()
    (tmp_path / 'link').symlink_to('target', target_is_directory=True)
    symlink_to = Path.symlink_to
    kinds: list[bool] = []

    def spy(self: Path, target: str, target_is_directory: bool = False) -> None:
        kinds.append(target_is_directory)
        symlink_to(self, target, target_is_directory)

    monkeypatch.setattr(Path, 'symlink_to', spy)
    await Workspace(LocalWorkspaceBackend(tmp_path)).copy('link', 'sub/link')

    assert kinds == [True]
    assert os.readlink(tmp_path / 'sub' / 'link') == 'target'


async def test_a_copy_is_staged_under_a_fixed_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On Windows, joining a name such as `C:report.txt` onto the staging directory would leave it."""
    (tmp_path / 'a.txt').write_text('a')
    replace = os.replace
    staged: list[Path] = []

    def spy(src: str | Path, dst: str | Path) -> None:
        staged.append(Path(src))
        replace(src, dst)

    monkeypatch.setattr(os, 'replace', spy)
    await Workspace(LocalWorkspaceBackend(tmp_path)).copy('a.txt', 'C:report.txt')

    assert [(path.name, path.parent.parent.resolve()) for path in staged] == [('payload', tmp_path.resolve())]
    assert _tree(tmp_path) == {'C:report.txt': 'a', 'a.txt': 'a'}


def _supports_user_xattrs(directory: Path) -> bool:
    """Whether files in `directory` can have `user.*` extended attributes."""
    if not hasattr(os, 'setxattr'):  # pragma: no cover
        return False
    probe = directory / 'probe'
    probe.write_text('')
    try:
        os.setxattr(probe, 'user.pydantic_ai', b'x')
    except OSError:  # pragma: no cover
        return False
    finally:
        probe.unlink()
    return True


@pytest.mark.parametrize('operation', ['copy', 'move across filesystems'])
async def test_a_copy_has_no_extended_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    """Such as Linux file capabilities, with which a program copied from a `nosuid` mount could gain privileges."""
    if not _supports_user_xattrs(tmp_path):  # pragma: no cover
        pytest.skip('the filesystem has no user extended attributes')
    (tmp_path / 'tool').write_text('t')
    (tmp_path / 'dir' / 'sub').mkdir(parents=True)
    (tmp_path / 'dir' / 'sub' / 'tool').write_text('t')
    for path in (tmp_path / 'tool', tmp_path / 'dir', tmp_path / 'dir' / 'sub', tmp_path / 'dir' / 'sub' / 'tool'):
        os.setxattr(path, 'user.pydantic_ai', b'x')
    if operation != 'copy':
        _cross_device_for(monkeypatch, tmp_path / 'tool', tmp_path / 'dir')
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    transfer = workspace.copy if operation == 'copy' else workspace.move

    await transfer('tool', 'tool-copy')
    await transfer('dir', 'dir-copy')

    copies = ('tool-copy', 'dir-copy', 'dir-copy/sub', 'dir-copy/sub/tool')
    user_attributes = {
        name: [attribute for attribute in os.listxattr(tmp_path / name) if attribute.startswith('user.')]
        for name in copies
    }
    assert user_attributes == {name: [] for name in copies}
    assert _tree(tmp_path)['dir-copy/sub/tool'] == 't'


@pytest.mark.parametrize('acl', [None, b'acl', 'unreadable', 'unremovable'])
async def test_a_move_across_filesystems_keeps_the_access_acl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, acl: bytes | str | None
) -> None:
    """The copy gets an access ACL from a default ACL of its new directory, which may let others read it."""
    (tmp_path / 'a.txt').write_text('a')
    _cross_device_for(monkeypatch, tmp_path / 'a.txt')
    calls: list[tuple[str, str, str]] = []

    def getxattr(path: str | Path, name: str, *, follow_symlinks: bool = True) -> bytes:
        calls.append(('get', Path(path).name, name))
        if isinstance(acl, bytes):
            return acl
        if acl == 'unreadable':
            raise PermissionError(errno.EACCES, 'Permission denied', str(path))
        raise OSError(errno.ENODATA, 'No data available')

    def removexattr(path: str | Path, name: str, *, follow_symlinks: bool = True) -> None:
        calls.append(('remove', Path(path).name, name))
        if acl == 'unremovable':
            raise PermissionError(errno.EPERM, 'Operation not permitted', str(path))
        raise OSError(errno.ENODATA, 'No data available')

    def setxattr(path: str | Path, name: str, value: bytes, flags: int = 0, *, follow_symlinks: bool = True) -> None:
        calls.append(('set', Path(path).name, f'{name}={value!r}'))

    monkeypatch.setattr(os, 'getxattr', getxattr, raising=False)
    monkeypatch.setattr(os, 'removexattr', removexattr, raising=False)
    monkeypatch.setattr(os, 'setxattr', setxattr, raising=False)
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    acl_name = 'system.posix_acl_access'

    if acl in ('unreadable', 'unremovable'):
        with pytest.raises(PermissionError):
            await workspace.move('a.txt', 'moved.txt')
        assert _tree(tmp_path) == {'a.txt': 'a'}
    else:
        await workspace.move('a.txt', 'moved.txt')
        assert _tree(tmp_path) == {'moved.txt': 'a'}

    get = ('get', 'a.txt', acl_name)
    expected = {
        None: [get, ('remove', 'payload', acl_name)],
        b'acl': [get, ('set', 'payload', f"{acl_name}=b'acl'")],
        'unreadable': [get],
        'unremovable': [get, ('remove', 'payload', acl_name)],
    }
    assert calls == expected[acl]
