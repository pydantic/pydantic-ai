"""Structured observation and liveness checks for detached harness `Shell` jobs."""

from __future__ import annotations

import contextlib
import json
import os
import shlex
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
    _powershell,
)
from pydantic_ai_harness.shell._jobs import Job
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .test_persistent import Recorder, shell, wait_for_exit

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]


async def _kill_job_group(job: Job) -> None:
    """Force-kill `job` and wait for its wrapper PID to disappear."""
    with contextlib.suppress(ProcessLookupError):
        if job.pgid is not None:
            os.killpg(job.pgid, signal.SIGKILL)
        else:
            os.kill(job.pid, signal.SIGKILL)
    await wait_for_exit(job.pid)


class _RaceWorkspace(LocalWorkspaceBackend):
    """Completes the job and removes its wrapper during `alive()`, simulating a completion race."""

    def __init__(
        self, working_dir: Path, *, finish_on_probe: Path, pid: int, pgid: int | None, fail_recheck: bool = False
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
        with contextlib.suppress(ProcessLookupError):
            if self.pgid is not None:
                os.killpg(self.pgid, signal.SIGKILL)
            else:
                os.kill(self.pid, signal.SIGKILL)
        await wait_for_exit(self.pid)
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
        no_ref: bool = False,
    ) -> None:
        super().__init__(working_dir)
        self.fail_read = fail_read
        self.fail_run = fail_run
        self.hang_run = hang_run
        self._no_ref = no_ref
        self.run_calls = 0

    @property
    def ref(self) -> WorkspaceRef | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        return None if self._no_ref else super().ref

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
        if isinstance(self.fail_run, CommandResult):
            return self.fail_run
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _FakeWindowsBackend:
    """Minimal Windows backend to exercise `CommandHandle` Windows branches on POSIX CI."""

    workspace_platform = 'windows'
    ref = WorkspaceRef(provider='windows', id='C:\\work')

    def __init__(self, files: dict[str, bytes], answer: str) -> None:
        self.files = files
        self.answer = answer
        self.scripts: list[str] = []

    async def working_dir(self) -> str:
        return 'C:\\work'

    async def read_bytes(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    async def write_bytes(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def stat(self, path: str) -> object:
        raise NotImplementedError

    async def list_dir(self, path: str) -> list[object]:
        return []

    async def make_dir(self, path: str) -> None:
        pass

    async def remove(self, path: str) -> None:
        self.files.pop(path, None)

    async def exists(self, path: str) -> bool:
        return path in self.files

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        assert isinstance(command, str) and shell
        self.scripts.append(command)
        return CommandResult(exit_code=0, stdout=self.answer, stderr='')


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
    assert handle.directory == str(Path(event.status_path).parent)
    assert handle.job_id == Path(event.status_path).parent.name
    # A second Workspace for the same directory produces the same deduplication key.
    other = CommandHandle.from_event(Workspace(LocalWorkspaceBackend(tmp_path)), event)
    assert handle.key == other.key

    job = await Job.attach(workspace, handle.directory, combined=True)
    assert job is not None
    try:
        assert await handle.status() == CommandStatus(state='running')
        await job.kill()
        assert await handle.status() == CommandStatus(state='finished', exit_code=143)
    finally:
        await _kill_job_group(job)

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
    timeout_job = await Job.attach(workspace, timeout_handle.directory, combined=True)
    assert timeout_job is not None
    try:
        assert await timeout_handle.status() == CommandStatus(state='running')
        marker.write_text('go', encoding='utf-8')
        await wait_for_exit(timeout_job.pid)
        assert await timeout_handle.status() == CommandStatus(state='finished', exit_code=7)
    finally:
        await _kill_job_group(timeout_job)


async def test_finished_status_uses_fast_path_without_running_probe(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'exit 0', 'mode': 'foreground'}, capabilities=[recorder])
    event = recorder.finished
    assert event.exit_code == 0

    backend = _FaultyWorkspace(tmp_path)
    handle = CommandHandle.from_event(Workspace(backend), event)
    assert await handle.status() == CommandStatus(state='finished', exit_code=0)
    assert backend.run_calls == 0


async def test_abrupt_loss_and_pid_reuse_report_lost(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    handle = CommandHandle.from_event(workspace, recorder.finished)
    job = await Job.attach(workspace, handle.directory, combined=True)
    assert job is not None
    try:
        assert await handle.status() == CommandStatus(state='running')
        await _kill_job_group(job)
        assert await handle.status() == CommandStatus(state='lost')
    finally:
        await _kill_job_group(job)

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
        {'command': f'sleep 60 & printf x > {shlex.quote(str(ready))}; wait', 'mode': 'background'},
        capabilities=[recorder],
    )
    workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    handle = CommandHandle.from_event(workspace, recorder.finished)
    job = await Job.attach(workspace, handle.directory, combined=True)
    assert job is not None and job.pgid is not None
    try:
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            assert await run_sync(ready.read_bytes) == b'x'
        assert await handle.status() == CommandStatus(state='running')
        # Kill only the wrapper; the sleep child stays in the process group with no leader.
        os.kill(job.pid, signal.SIGKILL)
        await wait_for_exit(job.pid)
        assert await handle.status() == CommandStatus(state='running')
        # Deleting the job directory after the first probe still probes with the cached identity.
        await job.cleanup()
        assert await handle.status() == CommandStatus(state='running')
        await _kill_job_group(job)
        assert await handle.status() == CommandStatus(state='lost')
    finally:
        await _kill_job_group(job)

    # A legacy job without an identity file falls back to `kill -0`.
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    legacy = CommandHandle.from_event(workspace, recorder.finished)
    legacy_job = await Job.attach(workspace, legacy.directory, combined=True)
    assert legacy_job is not None
    try:
        (Path(legacy.directory) / 'identity').unlink()
        assert await legacy.status() == CommandStatus(state='running')
        await _kill_job_group(legacy_job)
        assert await legacy.status() == CommandStatus(state='lost')
    finally:
        await _kill_job_group(legacy_job)


async def test_completion_race_resolves_finished_and_recheck_error_reports_unknown(tmp_path: Path) -> None:
    for fail_recheck, expected in (
        (False, CommandStatus(state='finished', exit_code=0)),
        (True, CommandStatus(state='unknown')),
    ):
        recorder = Recorder()
        await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
        event = recorder.finished
        base_workspace = Workspace(LocalWorkspaceBackend(tmp_path))
        job = await Job.attach(base_workspace, str(Path(event.status_path).parent), combined=True)
        assert job is not None
        try:
            race_workspace = Workspace(
                _RaceWorkspace(
                    tmp_path,
                    finish_on_probe=Path(event.status_path),
                    pid=job.pid,
                    pgid=job.pgid,
                    fail_recheck=fail_recheck,
                )
            )
            handle = CommandHandle.from_event(race_workspace, event)
            assert await handle.status() == expected
        finally:
            await _kill_job_group(job)


async def test_probe_failures_timeouts_and_missing_handles_do_not_falsely_report_dead(tmp_path: Path) -> None:
    recorder = Recorder()
    await shell(tmp_path, {'command': 'sleep 60', 'mode': 'background'}, capabilities=[recorder])
    event = recorder.finished
    base_workspace = Workspace(LocalWorkspaceBackend(tmp_path))
    job = await Job.attach(base_workspace, str(Path(event.status_path).parent), combined=True)
    assert job is not None
    try:
        for backend in (
            _FaultyWorkspace(tmp_path, fail_read='status.json'),
            _FaultyWorkspace(tmp_path, fail_read='handle'),
            _FaultyWorkspace(tmp_path, fail_read='identity'),
            _FaultyWorkspace(tmp_path, fail_run=WorkspaceError('probe failed')),
            _FaultyWorkspace(tmp_path, fail_run=CommandResult(exit_code=1, stdout='', stderr='boom')),
            _FaultyWorkspace(tmp_path, fail_run=CommandResult(exit_code=0, stdout='wat', stderr='')),
            _FaultyWorkspace(tmp_path, hang_run=True),
        ):
            handle = CommandHandle.from_event(Workspace(backend), event)
            assert await handle.status(timeout=0.05) == CommandStatus(state='unknown')

        # Workspace with ref=None has no stable deduplication key.
        refless = _FaultyWorkspace(tmp_path, no_ref=True)
        refless_handle = CommandHandle.from_event(Workspace(refless), event)
        assert refless_handle.key is None
    finally:
        await _kill_job_group(job)

    # Missing both status.json and handle before first attach -> lost.
    gone = CommandHandle(workspace=base_workspace, status_path=str(tmp_path / 'gone' / 'status.json'))
    assert await gone.status() == CommandStatus(state='lost')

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

    # Malformed handle file -> unknown.
    bad_handle = tmp_path / 'bad_handle'
    bad_handle.mkdir()
    (bad_handle / 'status.json').write_text('{"pid": 1, "exit_code": null}', encoding='utf-8')
    (bad_handle / 'handle').write_text('not-a-pid\n', encoding='utf-8')
    assert await CommandHandle(workspace=base_workspace, status_path=str(bad_handle / 'status.json')).status() == (
        CommandStatus(state='unknown')
    )


async def test_windows_workspace_alive_probe() -> None:
    files = {
        'C:\\work\\job\\status.json': b'{"pid": 42, "exit_code": null}',
        'C:\\work\\job\\handle': b'42 -',
        'C:\\work\\job\\wrapper.started': b'133500000000000000\r\n',
    }
    alive_backend = _FakeWindowsBackend(files, 'alive')
    alive_handle = CommandHandle.from_event(
        Workspace(alive_backend),
        CommandFinishedEvent(
            pid=42,
            output_path='C:\\work\\job\\output.log',
            status_path='C:\\work\\job\\status.json',
            exit_code=None,
            truncated=False,
        ),
    )
    assert await alive_handle.status() == CommandStatus(state='running')
    assert 'Get-Process -Id 42' in alive_backend.scripts[0]
    assert '133500000000000000' in alive_backend.scripts[0]

    gone_backend = _FakeWindowsBackend(files, 'gone')
    gone_handle = CommandHandle(workspace=Workspace(gone_backend), status_path='C:\\work\\job\\status.json')
    assert await gone_handle.status() == CommandStatus(state='lost')

    # Legacy Windows job without wrapper.started falls back to checking the wrapper PID.
    legacy_files = {
        'C:\\work\\job\\status.json': b'{"pid": 42, "exit_code": null}',
        'C:\\work\\job\\handle': b'42 -',
    }
    legacy_backend = _FakeWindowsBackend(legacy_files, 'alive')
    legacy_handle = CommandHandle(workspace=Workspace(legacy_backend), status_path='C:\\work\\job\\status.json')
    assert await legacy_handle.status() == CommandStatus(state='running')
    assert "$started = ''" in legacy_backend.scripts[0]

    # Tampered or blank wrapper.started (including Unicode smart quotes) reports unknown without running PowerShell.
    for bad_started in (b'\xe2\x80\x99; Write-Output injected; #', b'   \r\n'):
        bad_files = {**legacy_files, 'C:\\work\\job\\wrapper.started': bad_started}
        bad_backend = _FakeWindowsBackend(bad_files, 'alive')
        bad_handle = CommandHandle(workspace=Workspace(bad_backend), status_path='C:\\work\\job\\status.json')
        assert await bad_handle.status() == CommandStatus(state='unknown')
        assert bad_backend.scripts == []

    with pytest.raises(ValueError, match='Invalid Windows start time'):
        _powershell.alive_script('C:\\work\\job', pid=42, started='\u2019; Write-Output injected; #')
