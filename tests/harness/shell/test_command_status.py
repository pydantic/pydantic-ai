"""Structured observation and liveness checks for detached harness `Shell` jobs."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import signal
from collections.abc import Mapping
from pathlib import Path

import anyio
import pytest
from anyio.to_thread import run_sync

from pydantic_ai.workspaces import (
    CommandResult,
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceCommand,
    WorkspaceError,
    WorkspaceRef,
)
from pydantic_ai_harness.shell import (
    CommandFinishedEvent,
    CommandHandle,
    CommandStatus,
)
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .test_persistent import Recorder, shell, wait_for_exit

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


def _read_handle(directory: str | Path) -> tuple[int, int]:
    """Read `(pid, pgid)` from a job directory's `handle` file."""
    pid_s, pgid_s = (Path(directory) / 'handle').read_text(encoding='utf-8').split()
    pid = int(pid_s)
    return pid, int(pgid_s) if pgid_s.isdigit() else pid


async def _kill_job(pid: int, pgid: int, *, sig: signal.Signals = signal.SIGKILL) -> None:
    """Signal a detached job's process group and wait for its wrapper PID to disappear."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, sig)
    await wait_for_exit(pid)


class _RaceWorkspace(LocalWorkspaceBackend):
    """Completes the job and removes its wrapper during `Job.alive()`, simulating a completion race."""

    def __init__(
        self, working_dir: Path, *, finish_on_probe: Path, pid: int, pgid: int, fail_recheck: bool = False
    ) -> None:
        super().__init__(working_dir)
        self.finish_on_probe = finish_on_probe
        self.pid = pid
        self.pgid = pgid
        self.fail_recheck = fail_recheck
        self._status_reads = 0

    async def read_bytes(self, path: str) -> bytes:
        if Path(path) == self.finish_on_probe:
            self._status_reads += 1
            if self.fail_recheck and self._status_reads >= 2:
                raise WorkspaceError('transient status read error')
        return await super().read_bytes(path)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        # Publish exit_code right before reporting the process gone, matching the wrapper's publish-then-exit order.
        if not self.fail_recheck:
            await self.write_bytes(str(self.finish_on_probe), json.dumps({'pid': self.pid, 'exit_code': 0}).encode())
        await _kill_job(self.pid, self.pgid)
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _FaultyWorkspace(LocalWorkspaceBackend):
    """Injects targeted read, run, or hang failures for probe error handling tests."""

    def __init__(
        self,
        working_dir: Path,
        *,
        fail_read: str | None = None,
        fail_run: Exception | CommandResult | None = None,
        hang_run: bool = False,
    ) -> None:
        super().__init__(working_dir)
        self.fail_read = fail_read
        self.fail_run = fail_run
        self.hang_run = hang_run
        self.run_calls = 0

    async def read_bytes(self, path: str) -> bytes:
        if self.fail_read is not None and Path(path).name == self.fail_read:
            raise WorkspaceError(f'failed reading {self.fail_read}')
        return await super().read_bytes(path)

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        self.run_calls += 1
        if self.hang_run:
            await anyio.sleep_forever()
        if isinstance(self.fail_run, Exception):
            raise self.fail_run
        assert isinstance(self.fail_run, CommandResult)
        return self.fail_run


class _FakeWindowsBackend:
    """Minimal Windows backend to verify `CommandHandle` delegates to `Job.alive()` on Windows."""

    workspace_platform = 'windows'
    ref = WorkspaceRef(provider='windows', id='C:\\work')

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    async def working_dir(self) -> str:
        raise NotImplementedError

    async def read_bytes(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def write_bytes(self, path: str, data: bytes) -> None:
        raise NotImplementedError

    async def stat(self, path: str) -> object:
        raise NotImplementedError

    async def list_dir(self, path: str) -> list[object]:
        raise NotImplementedError

    async def make_dir(self, path: str) -> None:
        raise NotImplementedError

    async def remove(self, path: str) -> None:
        raise NotImplementedError

    async def exists(self, path: str) -> bool:
        raise NotImplementedError

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        raise NotImplementedError


async def test_running_background_job_foreground_timeout_and_clean_finish(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(
        tmp_path,
        {'command': 'sleep 60 & sleep 60 & wait', 'mode': 'background'},
        capabilities=[recorder],
    )
    event = recorder.finished
    assert event.exit_code is None

    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    handle = CommandHandle.from_event(workspace, event)
    assert handle is not None
    assert handle.directory == str(Path(event.status_path).parent)

    pid, pgid = _read_handle(handle.directory)
    try:
        assert await handle.status() == CommandStatus(state='running')
        await _kill_job(pid, pgid, sig=signal.SIGTERM)
        assert await handle.status() == CommandStatus(state='finished', exit_code=143)
    finally:
        await _kill_job(pid, pgid)

    # A foreground call that times out also survives its wait and reports running until it finishes.
    recorder = Recorder()
    marker = tmp_path / 'release'
    await shell(
        tmp_path,
        {'command': f'while [ ! -e {marker} ]; do sleep 0.02; done; exit 7', 'mode': 'foreground', 'timeout': 0.15},
        capabilities=[recorder],
    )
    timeout_event = recorder.finished
    assert timeout_event.exit_code is None
    timeout_handle = CommandHandle.from_event(workspace, timeout_event)
    assert timeout_handle is not None
    t_pid, t_pgid = _read_handle(timeout_handle.directory)
    try:
        assert await timeout_handle.status() == CommandStatus(state='running')
        marker.write_text('go', encoding='utf-8')
        await wait_for_exit(t_pid)
        assert await timeout_handle.status() == CommandStatus(state='finished', exit_code=7)
    finally:
        await _kill_job(t_pid, t_pgid)


async def test_finished_status_uses_fast_path_without_running_probe(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'exit 0', 'mode': 'foreground'}, capabilities=[recorder])
    event = recorder.finished
    assert event.exit_code == 0

    backend = _FaultyWorkspace(tmp_path)
    handle = CommandHandle.from_event(Workspace(backend), event)
    assert handle is not None
    assert await handle.status() == CommandStatus(state='finished', exit_code=0)
    assert backend.run_calls == 0


async def test_abrupt_loss_and_pid_reuse_report_lost(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    handle = CommandHandle.from_event(workspace, recorder.finished)
    assert handle is not None
    pid, pgid = _read_handle(handle.directory)
    try:
        assert await handle.status() == CommandStatus(state='running')
        await _kill_job(pid, pgid)
        assert await handle.status() == CommandStatus(state='lost')
    finally:
        await _kill_job(pid, pgid)

    # A different live process holding the handle's PID/PGID does not match the recorded identity -> lost.
    reused_dir = tmp_path / 'reused'
    reused_dir.mkdir()
    (reused_dir / 'status.json').write_text(json.dumps({'pid': os.getpid(), 'exit_code': None}), encoding='utf-8')
    (reused_dir / 'handle').write_text(f'{os.getpid()} {os.getpid()}\n', encoding='utf-8')
    (reused_dir / 'identity').write_text(f'{os.getpid()} stale-boot 0\n', encoding='utf-8')
    reused = CommandHandle(workspace=workspace, status_path=str(reused_dir / 'status.json'))
    assert await reused.status() == CommandStatus(state='lost')


async def test_leaderless_process_group_legacy_identity_and_deleted_directory(tmp_path: Path) -> None:
    # A child that survives after its wrapper dies with SIGKILL keeps the job running until the group empties.
    recorder = Recorder()
    ready = tmp_path / 'child.fifo'
    os.mkfifo(ready)
    await shell(
        tmp_path,
        {'command': f'sleep 60 & printf $! > {shlex.quote(str(ready))}; wait', 'mode': 'background'},
        capabilities=[recorder],
    )
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    handle = CommandHandle.from_event(workspace, recorder.finished)
    assert handle is not None
    pid, pgid = _read_handle(handle.directory)
    try:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            child = int(await run_sync(ready.read_bytes))
        assert await handle.status() == CommandStatus(state='running')
        # Kill only the wrapper; the sleep child stays in the process group with no leader.
        os.kill(pid, signal.SIGKILL)
        await wait_for_exit(pid)
        assert await handle.status() == CommandStatus(state='running')
        # Deleting the job directory after attach keeps probing the surviving group via `Job.alive()`.
        shutil.rmtree(handle.directory)
        assert await handle.status() == CommandStatus(state='running')
        await _kill_job(pid, pgid)
        # The orphaned child lingers as a zombie until init reaps it.
        await wait_for_exit(child)
        assert await handle.status() == CommandStatus(state='lost')
    finally:
        await _kill_job(pid, pgid)

    # A legacy job without an identity file falls back to `kill -0`.
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    legacy = CommandHandle.from_event(workspace, recorder.finished)
    assert legacy is not None
    l_pid, l_pgid = _read_handle(legacy.directory)
    try:
        (Path(legacy.directory) / 'identity').unlink()
        assert await legacy.status() == CommandStatus(state='running')
        await _kill_job(l_pid, l_pgid)
        assert await legacy.status() == CommandStatus(state='lost')
    finally:
        await _kill_job(l_pid, l_pgid)


async def test_completion_race_resolves_finished_and_recheck_error_reports_unknown(tmp_path: Path) -> None:
    for fail_recheck, expected in (
        (False, CommandStatus(state='finished', exit_code=0)),
        (True, CommandStatus(state='unknown')),
    ):
        recorder = Recorder()
        await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
        event = recorder.finished
        pid, pgid = _read_handle(Path(event.status_path).parent)
        try:
            race_workspace = Workspace(
                _RaceWorkspace(
                    tmp_path,
                    finish_on_probe=Path(event.status_path),
                    pid=pid,
                    pgid=pgid,
                    fail_recheck=fail_recheck,
                )
            )
            handle = CommandHandle.from_event(race_workspace, event)
            assert handle is not None
            assert await handle.status() == expected
        finally:
            await _kill_job(pid, pgid)


async def test_probe_failures_timeouts_and_missing_handles_do_not_falsely_report_dead(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    event = recorder.finished
    base_workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    pid, pgid = _read_handle(Path(event.status_path).parent)
    try:
        for backend in (
            _FaultyWorkspace(tmp_path, fail_read='status.json'),
            _FaultyWorkspace(tmp_path, fail_read='handle'),
            _FaultyWorkspace(tmp_path, fail_run=WorkspaceError('probe failed')),
            _FaultyWorkspace(tmp_path, fail_run=CommandResult(exit_code=1, stdout='', stderr='boom')),
            _FaultyWorkspace(tmp_path, fail_run=CommandResult(exit_code=0, stdout='wat', stderr='')),
            _FaultyWorkspace(tmp_path, hang_run=True),
        ):
            handle = CommandHandle.from_event(Workspace(backend), event)
            assert handle is not None
            assert await handle.status(timeout=0.05) == CommandStatus(state='unknown')
    finally:
        await _kill_job(pid, pgid)

    # Missing both status.json and handle before first attach -> lost.
    gone = CommandHandle(workspace=base_workspace, status_path=str(tmp_path / 'gone' / 'status.json'))
    assert await gone.status() == CommandStatus(state='lost')

    # Embedded NUL in status_path causes the local backend to raise ValueError -> unknown, never escapes.
    nul_handle = CommandHandle(workspace=base_workspace, status_path=str(tmp_path / 'bad\x00job' / 'status.json'))
    assert await nul_handle.status() == CommandStatus(state='unknown')

    # Pending status.json with missing handle -> unknown; once status.json finishes -> finished.
    no_handle = tmp_path / 'no_handle'
    no_handle.mkdir()
    (no_handle / 'status.json').write_text('{"pid": 1, "exit_code": null}', encoding='utf-8')
    pending_handle = CommandHandle(workspace=base_workspace, status_path=str(no_handle / 'status.json'))
    assert await pending_handle.status() == CommandStatus(state='unknown')

    # Status finishes between initial pending read and missing-handle recheck.
    class _FinishOnMissingHandle(LocalWorkspaceBackend):
        async def read_bytes(self, path: str) -> bytes:
            if Path(path).name == 'handle':
                await self.write_bytes(str(no_handle / 'status.json'), b'{"pid": 1, "exit_code": 9}')
            return await super().read_bytes(path)

    finishing = CommandHandle(
        workspace=Workspace(_FinishOnMissingHandle(tmp_path)), status_path=str(no_handle / 'status.json')
    )
    assert await finishing.status() == CommandStatus(state='finished', exit_code=9)

    # Malformed, non-ASCII digit (`²`), or oversized handle file -> unknown, never raises.
    bad_handle = tmp_path / 'bad_handle'
    bad_handle.mkdir()
    (bad_handle / 'status.json').write_text('{"pid": 1, "exit_code": null}', encoding='utf-8')
    for handle_text in ('not-a-pid\n', '² -\n', '1 ' + '0' * 5000 + '\n'):
        (bad_handle / 'handle').write_text(handle_text, encoding='utf-8')
        assert await CommandHandle(workspace=base_workspace, status_path=str(bad_handle / 'status.json')).status() == (
            CommandStatus(state='unknown')
        )

    # Non-ASCII digit in the PGID field (`²`) falls back to wrapper-PID-only rather than raising ValueError.
    (bad_handle / 'handle').write_text(f'{os.getpid()} ²\n', encoding='utf-8')
    (bad_handle / 'identity').write_text(f'{os.getpid()} stale-boot 0\n', encoding='utf-8')
    assert await CommandHandle(workspace=base_workspace, status_path=str(bad_handle / 'status.json')).status() == (
        CommandStatus(state='lost')
    )

    # Deeply nested (RecursionError), oversized, or malformed status.json -> unknown, never raises.
    bad_status = tmp_path / 'bad_status'
    bad_status.mkdir()
    (bad_status / 'handle').write_text(f'{os.getpid()} {os.getpid()}\n', encoding='utf-8')
    bad_status_path = bad_status / 'status.json'
    for payload in (
        '[' * 1500 + ']' * 1500,
        '{' + ' ' * 5000 + '}',
        '{"pid": 1, "exit_code": true}',
        '{"pid": 1}',
        'not-json',
    ):
        bad_status_path.write_text(payload, encoding='utf-8')
        assert await CommandHandle(workspace=base_workspace, status_path=str(bad_status_path)).status() == (
            CommandStatus(state='unknown')
        )


async def test_windows_workspace_reports_unknown_while_pending() -> None:
    job_dir = f'C:\\work\\.pydantic-ai-harness\\shell\\{"a" * 32}'
    pending_backend = _FakeWindowsBackend(
        {
            f'{job_dir}\\status.json': b'{"pid": 42, "exit_code": null}',
            f'{job_dir}\\handle': b'42 -',
        }
    )
    pending_handle = CommandHandle.from_event(
        Workspace(pending_backend),
        CommandFinishedEvent(
            pid=42,
            output_path=f'{job_dir}\\output.log',
            status_path=f'{job_dir}\\status.json',
            exit_code=None,
            truncated=False,
        ),
    )
    assert pending_handle is not None
    assert await pending_handle.status() == CommandStatus(state='unknown')

    finished_backend = _FakeWindowsBackend({f'{job_dir}\\status.json': b'{"pid": 42, "exit_code": 0}'})
    finished_handle = CommandHandle(workspace=Workspace(finished_backend), status_path=f'{job_dir}\\status.json')
    assert await finished_handle.status() == CommandStatus(state='finished', exit_code=0)

    gone_backend = _FakeWindowsBackend({})
    gone_handle = CommandHandle(workspace=Workspace(gone_backend), status_path=f'{job_dir}\\status.json')
    assert await gone_handle.status() == CommandStatus(state='lost')


def test_from_event_rejects_paths_outside_workspace_shell_directory(tmp_path: Path) -> None:
    work = tmp_path / 'work'
    work.mkdir()
    other = tmp_path / 'other'
    other.mkdir()
    workspace = Workspace(LocalWorkspaceBackend(work))
    job_id = 'a' * 32

    def _event(status_path: str) -> CommandFinishedEvent:
        return CommandFinishedEvent(
            pid=1, output_path='out.log', status_path=status_path, exit_code=None, truncated=False
        )

    valid = str(work / f'.pydantic-ai-harness/shell/{job_id}/status.json')
    handle = CommandHandle.from_event(workspace, _event(valid))
    assert handle is not None
    assert handle.directory == str(work / f'.pydantic-ai-harness/shell/{job_id}')

    for bad_path in (
        f'.pydantic-ai-harness/shell/{job_id}/status.json',
        str(work / 'status.json'),
        str(work / f'.pydantic-ai-harness/shell/{job_id}/other.json'),
        str(work / '.pydantic-ai-harness/shell/../../etc/status.json'),
        str(work / f'.pydantic-ai-harness/shell/{job_id}/nested/status.json'),
        str(work / '.pydantic-ai-harness/shell/not-a-job-id/status.json'),
        str(work / f'.pydantic-ai-harness/shell/{"a" * 16}\x00{"a" * 15}/status.json'),
        str(other / f'.pydantic-ai-harness/shell/{job_id}/status.json'),
        f'//evil/share/.pydantic-ai-harness/shell/{job_id}/status.json',
    ):
        assert CommandHandle.from_event(workspace, _event(bad_path)) is None

    win_ws = Workspace(_FakeWindowsBackend({}))
    for bad_win in (
        f'\\\\evil\\share\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
        f'\\work\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
        f'C:\\other\\.pydantic-ai-harness\\shell\\{job_id}\\status.json',
    ):
        assert CommandHandle.from_event(win_ws, _event(bad_win)) is None
    assert (
        CommandHandle.from_event(win_ws, _event(f'C:\\work\\.pydantic-ai-harness\\shell\\{job_id}\\status.json'))
        is not None
    )

    class _RemoteWindowsBackend(_FakeWindowsBackend):
        ref = WorkspaceRef(provider='remote-win', id='vm-1')

    remote_win_ws = Workspace(_RemoteWindowsBackend({}))
    assert (
        CommandHandle.from_event(remote_win_ws, _event(f'\\work\\.pydantic-ai-harness\\shell\\{job_id}\\status.json'))
        is None
    )
    assert (
        CommandHandle.from_event(
            remote_win_ws, _event(f'D:\\sandbox\\.pydantic-ai-harness\\shell\\{job_id}\\status.json')
        )
        is not None
    )

    class _RemotePosixBackend(LocalWorkspaceBackend):
        @property
        def ref(self) -> WorkspaceRef:
            return WorkspaceRef(provider='docker', id='container-1')

    remote_ws = Workspace(_RemotePosixBackend(work))
    assert (
        CommandHandle.from_event(remote_ws, _event(f'/workspace/.pydantic-ai-harness/shell/{job_id}/status.json'))
        is not None
    )
    assert CommandHandle.from_event(remote_ws, _event('/etc/status.json')) is None
    assert (
        CommandHandle.from_event(remote_ws, _event(f'/work\x00/.pydantic-ai-harness/shell/{job_id}/status.json'))
        is None
    )

    class _ReflessBackend(LocalWorkspaceBackend):
        @property
        def ref(self) -> WorkspaceRef | None:  # pyright: ignore[reportIncompatibleMethodOverride]
            return None

    refless_ws = Workspace(_ReflessBackend(work))
    assert CommandHandle.from_event(refless_ws, _event(valid)) is not None
    assert CommandHandle.from_event(refless_ws, _event('/etc/status.json')) is None
