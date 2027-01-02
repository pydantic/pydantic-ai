"""Real subprocess regressions for `Shell.max_log_bytes`, which bounds background and `shell` job logs."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import sys
from collections.abc import Mapping
from pathlib import Path

import anyio
import pytest

from pydantic_ai.workspaces import CommandResult, FileEntry, LocalWorkspaceBackend, WorkspaceCommand
from pydantic_ai_harness.shell import CommandProgressEvent, Shell

from .._tool_calls import call_tool
from ._context import PAST_DEADLINE, SET_DEADLINE, bounded_until, run_context
from .test_persistent import Recorder, shell

pytestmark = [pytest.mark.skipif(os.name == 'nt', reason='POSIX shell commands and process groups')]

NOTICE = '[Log exceeded max_log_bytes=2000; earlier output was cleared.]'
CHATTY = f"{SET_DEADLINE}; until {PAST_DEADLINE}; do printf '%01000d\\n' 0{{redirect}}; sleep 0.01; done"
"""Writes about 100 KB a second until stopped, or until the deadline `SET_DEADLINE` sets has passed."""


@pytest.fixture(autouse=True)
def fast_log_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('pydantic_ai_harness.shell._jobs._LOG_CHECK_INTERVAL', 0.05)


def _handle(output: str, label: str) -> Path:
    return Path(output.split(f'{label}: ', 1)[1].split('\n', 1)[0])


async def _wait_for_notice(log: Path) -> None:
    with anyio.fail_after(30):
        while NOTICE not in log.read_text(encoding='utf-8', errors='replace'):
            await anyio.sleep(0.05)


def _script(command: WorkspaceCommand) -> str:
    """The shell script `command` runs: a job log is read with one, and a job is launched with `sh -c <script> ...`."""
    return command if isinstance(command, str) else command[2]


WAIT_WATCH_STOP = bounded_until('[ -e "$dir/watch.stop" ]')
WAIT_RELEASE = bounded_until('[ -e "$dir/release" ]')
LOG_CLEARED = '[ "$(cat .pydantic-ai-harness/shell/*/log_clears 2> /dev/null | wc -c)" -ge 2 ]'


class _FirstReadMarked(LocalWorkspaceBackend):
    """Creates a `read` file once the first read of the start of a job log that returns output is kept.

    The events check `log_clears` after each read, so the marker waits for that check: a clear the command causes
    after the marker can no longer drop the chunk.
    """

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.markers = working_dir
        self.started = False

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        result = await super().run(command, shell=shell, env=env, timeout=timeout)
        if 'tail -c +1 ' in script and result.stdout.strip():
            self.started = True
        return result

    async def stat(self, path: str) -> FileEntry:
        try:
            return await super().stat(path)
        finally:  # `log_clears` is missing until the first clear
            if self.started and path.endswith('/log_clears'):
                (self.markers / 'read').touch()


class _ReadsHeldUntilWritten(_FirstReadMarked):
    """Also holds reads past the start of a job log until `written` exists."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        if 'tail -c +' in script and 'tail -c +1 ' not in script:
            with anyio.fail_after(10):
                while not await anyio.Path(self.markers / 'written').exists():
                    # A slow event poller may not read again until `written` exists, so nothing is held.
                    await anyio.sleep(0.01)  # pragma: lax no cover
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _ClearedOnEveryRead(LocalWorkspaceBackend):
    """Reports a new `max_log_bytes` clear of every job's log each time a log is read."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.jobs = working_dir / '.pydantic-ai-harness' / 'shell'

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        result = await super().run(command, shell=shell, env=env, timeout=timeout)
        if 'tail -c +' in script:
            await anyio.to_thread.run_sync(self._clear_every_log)
        return result

    def _clear_every_log(self) -> None:
        for job in self.jobs.iterdir():
            with (job / 'log_clears').open('ab') as clears:
                clears.write(b'xx')


class _ClearedOnEverySize(LocalWorkspaceBackend):
    """Reports a new `max_log_bytes` clear of a job's log each time the log's size is read, leaving the log as is.

    Reading the size past the event budget also creates `checked` in the working directory, for the command to end on.
    """

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.checked = working_dir / 'checked'

    async def stat(self, path: str) -> FileEntry:
        entry = await super().stat(path)
        if path.endswith('/output.log'):
            await anyio.to_thread.run_sync(self._clear, Path(path))
            await anyio.Path(self.checked).touch()
        return entry

    @staticmethod
    def _clear(log: Path) -> None:
        with (log.parent / 'log_clears').open('ab') as clears:
            clears.write(b'xx')


class _ClearsAroundReads(LocalWorkspaceBackend):
    """Plays the watcher by hand: the first read past the log's start lands while a clear is under way.

    That read only starts the clear (the first `log_clears` byte); the next one empties the log, leaves the notice,
    finishes the clear, and creates `cleared`, which the command waits for.
    """

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.markers = working_dir
        self.steps = 0

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        if 'tail -c +' in script and 'tail -c +1 ' not in script and self.steps < 2:
            await anyio.to_thread.run_sync(self._step)
        return await super().run(command, shell=shell, env=env, timeout=timeout)

    def _step(self) -> None:
        [job] = (self.markers / '.pydantic-ai-harness' / 'shell').iterdir()
        if self.steps:
            (job / 'output.log').write_text(f'{NOTICE}\n')
        with (job / 'log_clears').open('ab') as clears:
            clears.write(b'x')
        if self.steps:
            (self.markers / 'cleared').touch()
        self.steps += 1


class _ClearedAgainDuringTheReread(LocalWorkspaceBackend):
    """Clears the log, as the watcher would, before the first read past its start and again before the read after it."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.markers = working_dir
        self.clears = 0

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        if 'tail -c +' in script and (self.clears or 'tail -c +1 ' not in script) and self.clears < 2:
            await anyio.to_thread.run_sync(self._clear)
        return await super().run(command, shell=shell, env=env, timeout=timeout)

    def _clear(self) -> None:
        [job] = (self.markers / '.pydantic-ai-harness' / 'shell').iterdir()
        (job / 'output.log').write_text(f'{NOTICE}\n')
        with (job / 'log_clears').open('ab') as clears:
            clears.write(b'xx')
        self.clears += 1
        if self.clears == 2:
            (self.markers / 'cleared').touch()


class _TermIgnored(LocalWorkspaceBackend):
    """Launches jobs with `SIGTERM` ignored, which a shell can't trap, so no `TERM` stops the log watcher."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if not isinstance(command, str) and 'wrapper=' in _script(command):
            sh, flag, script, *arguments = command
            command = [sh, flag, f"trap '' TERM\n{script}", *arguments]
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _WatcherTrapsLate(LocalWorkspaceBackend):
    """Launches jobs whose log watcher sets its `TERM` trap only once the wrapper has started to stop it.

    The wrapper stops it before its trap is set, as when a loaded machine is slow to start it.
    """

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        if not isinstance(command, str) and 'wrapper=' in _script(command):
            sh, flag, script, *arguments = command
            late = script.replace(
                'watch_logs() {\n  trap',
                f'watch_logs() {{\n  {WAIT_WATCH_STOP}\n  trap',
            )
            assert late != script
            command = [sh, flag, late, *arguments]
        return await super().run(command, shell=shell, env=env, timeout=timeout)


class _HeldAtWatcherFork(LocalWorkspaceBackend):
    """Launches a job whose wrapper creates `forking` just before it forks the log watcher, then waits for `release`.

    Serves only the launch: the test reads the job's files directly.
    """

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        assert not isinstance(command, str)
        sh, flag, script, *arguments = command
        held = script.replace(
            'watch_logs "$6" "$7" &',
            f': > "$dir/forking"; {WAIT_RELEASE}; watch_logs "$6" "$7" &',
        )
        assert held != script
        return await super().run([sh, flag, held, *arguments], shell=shell, env=env, timeout=timeout)


class _ClearedWhileCounted(_FirstReadMarked):
    """Clears the log, as the watcher would, at the first read from its start once the command has exited."""

    def __init__(self, working_dir: Path) -> None:
        super().__init__(working_dir)
        self.cleared = False

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        script = _script(command)
        if 'tail -c +1 ' in script and not self.cleared:
            await anyio.to_thread.run_sync(self._clear_once_exited)
        return await super().run(command, shell=shell, env=env, timeout=timeout)

    def _clear_once_exited(self) -> None:
        [job] = (self.markers / '.pydantic-ai-harness' / 'shell').iterdir()
        status = job / 'status.json'
        if status.exists() and json.loads(status.read_text())['exit_code'] is not None:
            (job / 'output.log').write_text(f'{NOTICE}\n')
            (job / 'log_clears').write_bytes(b'xx')
            self.cleared = True


class TestShellLogLimits:
    @pytest.mark.parametrize('limit', [0, -1, True, sys.maxsize + 1])
    def test_invalid(self, limit: int) -> None:
        with pytest.raises(ValueError, match='max_log_bytes'):
            Shell(max_log_bytes=limit).get_toolset()

    async def test_command_reading_its_own_log_finishes(self, tmp_path: Path) -> None:
        # Each line read from the log is appended to it again; without a limit this never reaches the end.
        command = (
            'echo seed; for log in .pydantic-ai-harness/shell/*/output.log; do '
            'while IFS= read -r line; do echo "$line"; done < "$log"; done'
        )
        output = await shell(tmp_path, {'command': command, 'timeout': 60}, max_log_bytes=2000)
        assert '"exit_code": 0' in output
        log = _handle(output, 'Output')
        assert NOTICE in log.read_text(encoding='utf-8')
        assert log.stat().st_size < 1_000_000

    async def test_events_report_a_cleared_log(self, tmp_path: Path) -> None:
        # The first write is streamed before the second pushes the log past the limit and it is emptied.
        command = (
            f"printf '%01500d\\n' 0; {bounded_until('[ -e read ]')}; printf '%01500d\\n' 0; "
            f'{bounded_until(LOG_CLEARED)}; '
            'echo after'
        )
        recorder = Recorder()
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000), recorder],
            'shell',
            {'command': command, 'timeout': 30},
            workspace=_FirstReadMarked(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert recorder.output.startswith('0' * 1500)
        assert recorder.output.endswith(f'{NOTICE}\nafter\n')
        assert recorder.finished.truncated
        assert recorder.finished.line_count is None

    async def test_events_report_a_log_cleared_and_regrown_between_reads(self, tmp_path: Path) -> None:
        # The command overflows the log only once its start has been read, and writes past that point again
        # once the log has been emptied; the read after the first is held until then, so it lands in the
        # regrown log, and the events must start again from the notice.
        command = (
            f"printf '%01500d\\n' 0; {bounded_until('[ -e read ]')}; printf '%01500d\\n' 0; "
            f'{bounded_until(LOG_CLEARED)}; '
            "printf '%01800d\\n' 0; echo after; : > written"
        )
        recorder = Recorder()
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000), recorder],
            'shell',
            {'command': command, 'timeout': 30},
            workspace=_ReadsHeldUntilWritten(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert recorder.output.endswith(f'{NOTICE}\n{"0" * 1800}\nafter\n')
        assert recorder.finished.truncated
        assert recorder.finished.line_count is None

    async def test_events_skip_a_read_while_a_clear_is_under_way(self, tmp_path: Path) -> None:
        # A chunk read while a clear is under way is dropped, and the log is read again from its notice once it's done.
        recorder = Recorder()
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000), recorder],
            'shell',
            {'command': f'echo first; {bounded_until("[ -e cleared ]")}; echo after', 'timeout': 30},
            workspace=_ClearsAroundReads(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert recorder.output == f'first\n{NOTICE}\nafter\n'

    async def test_events_restart_after_a_clear_during_the_reread(self, tmp_path: Path) -> None:
        # The read from the start that follows one clear lands in the log of the next: it is dropped too.
        recorder = Recorder()
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000), recorder],
            'shell',
            {'command': f'echo first; {bounded_until("[ -e cleared ]")}; echo after', 'timeout': 30},
            workspace=_ClearedAgainDuringTheReread(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert recorder.output == f'first\n{NOTICE}\nafter\n'

    async def test_log_of_a_command_ending_between_checks_is_cleared(self, tmp_path: Path) -> None:
        # The command ends before the watcher's first check, which only its last check can catch.
        output = await shell(tmp_path, {'command': "printf '%03000d' 0", 'timeout': 30}, max_log_bytes=2000)
        assert '"exit_code": 0' in output
        assert _handle(output, 'Output').read_text() == f'{NOTICE}\n'

    async def test_a_log_holding_only_the_notice_is_left_alone(self, tmp_path: Path) -> None:
        # The notice alone is over this log limit; clearing it again would loop at every check.
        output = await shell(
            tmp_path, {'command': "printf '%0100d' 0; sleep 30", 'mode': 'background'}, max_log_bytes=10
        )
        group = int(output.split('kill -- -', 1)[1].split('`', 1)[0])
        clears = _handle(output, 'Output').parent / 'log_clears'
        status = _handle(output, 'Status')
        try:
            with anyio.fail_after(10):
                while not clears.exists() or clears.stat().st_size < 2:
                    await anyio.sleep(0.01)
                # The wrapper publishes the exit code only once the watcher has made its last check.
                os.killpg(group, signal.SIGTERM)
                while json.loads(status.read_text())['exit_code'] is None:
                    await anyio.sleep(0.01)
            assert clears.read_bytes() == b'xx'
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGTERM)

    async def test_finished_event_reports_a_clear_while_the_log_is_measured(self, tmp_path: Path) -> None:
        # The command exits only once the events have read its output, so the next read from the log's start, and
        # with it the clear, is the line count's.
        recorder = Recorder()
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000), recorder],
            'shell',
            {'command': f'echo first; {bounded_until("[ -e read ]")}', 'timeout': 30},
            workspace=_ClearedWhileCounted(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert recorder.finished.truncated
        assert recorder.finished.line_count is None

    async def test_logs_are_still_cleared_under_a_file_limit(self, tmp_path: Path) -> None:
        # The command fills `log_clears` up to the file limit (one `ulimit -f` block) before its output passes the
        # log limit, so the watcher's next write to it is past that limit, which applies to the command alone.
        # Linux stops a write that starts at the limit; macOS lets it through, so only Linux catches a limited watcher.
        command = (
            "for job in .pydantic-ai-harness/shell/*/; do ( trap '' XFSZ; printf '%01100d' 0 >> \"${job}log_clears\" ) "
            '2> /dev/null; wc -c < "${job}log_clears" > seeded.tmp; done; mv seeded.tmp seeded; '
            "printf '%0100d' 0; sleep 30"
        )
        toolset = Shell(max_file_bytes=20, max_log_bytes=10).get_toolset()
        async with toolset:
            started = await toolset.start_command(run_context(tmp_path), command)
            command_id = started.rsplit('ID: ', 1)[1]
            clears = tmp_path / '.pydantic-ai-harness' / 'shell' / command_id / 'log_clears'
            try:
                with anyio.fail_after(10):
                    while not (tmp_path / 'seeded').exists():
                        await anyio.sleep(0.01)
                    seeded = int((tmp_path / 'seeded').read_text())
                    while clears.stat().st_size < seeded + 2:
                        await anyio.sleep(0.01)
            finally:
                await toolset.stop_command(run_context(tmp_path), command_id)

    async def test_watcher_stops_without_its_signal(self, tmp_path: Path) -> None:
        # In a shell started with `TERM` ignored, no `TERM` stops the watcher; `watch.stop` still does.
        with anyio.fail_after(10):
            output = await call_tool(
                [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000)],
                'shell',
                {'command': 'true', 'timeout': 30},
                workspace=_TermIgnored(tmp_path),
            )
        assert '"exit_code": 0' in output

    async def test_log_is_cleared_when_the_watcher_is_stopped_before_its_trap(self, tmp_path: Path) -> None:
        # A `TERM` before the watcher's trap would end it before its last check.
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000)],
            'shell',
            {'command': "printf '%03000d' 0", 'timeout': 30},
            workspace=_WatcherTrapsLate(tmp_path),
        )
        assert '"exit_code": 0' in output
        assert _handle(output, 'Output').read_text() == f'{NOTICE}\n'

    async def test_group_term_as_the_watcher_is_forked_stops_the_job(self, tmp_path: Path) -> None:
        # A `TERM` with no `stop` file, as the model's stop command sends, before the command starts.
        output = await call_tool(
            [Shell[None](denied_commands=[], tools=['shell'], max_log_bytes=2000)],
            'shell',
            {'command': 'echo ran', 'mode': 'background'},
            workspace=_HeldAtWatcherFork(tmp_path),
        )
        group = int(output.split('kill -- -', 1)[1].split('`', 1)[0])
        status = _handle(output, 'Status')
        try:
            with anyio.fail_after(10):
                while not (status.parent / 'forking').exists():
                    await anyio.sleep(0.01)  # pragma: lax no cover
                os.killpg(group, signal.SIGTERM)
                (status.parent / 'release').touch()
                while json.loads(status.read_text())['exit_code'] is None:
                    await anyio.sleep(0.01)
            assert json.loads(status.read_text())['exit_code'] == 143
            assert 'ran' not in _handle(output, 'Output').read_text()
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)

    async def test_watcher_exits_once_the_wrapper_is_killed(self, tmp_path: Path) -> None:
        output = await shell(tmp_path, {'command': 'sleep 0.5', 'mode': 'background'}, max_log_bytes=2000)
        group = int(output.split('kill -- -', 1)[1].split('`', 1)[0])
        try:
            os.kill(int(output.split('PID: ', 1)[1].split(' ', 1)[0]), signal.SIGKILL)
            with anyio.fail_after(10):
                while True:
                    try:
                        os.killpg(group, 0)
                    except (ProcessLookupError, PermissionError):  # macOS: only zombies left
                        break
                    await anyio.sleep(0.05)
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)

    async def test_events_end_while_clears_keep_coming(self, tmp_path: Path) -> None:
        # Each restart after a clear reads the log again, so the events' byte budget still bounds the reads.
        recorder = Recorder()
        with anyio.fail_after(10):
            output = await call_tool(
                [Shell[None](denied_commands=[], tools=['shell']), recorder],
                'shell',
                {'command': "printf '%04000d\\n' 0", 'timeout': 30},
                workspace=_ClearedOnEveryRead(tmp_path),
            )
        assert '"exit_code": 0' in output
        assert recorder.finished.truncated
        assert recorder.finished.line_count is None

    @pytest.mark.parametrize('interval', [0.0, math.inf])
    async def test_progress_reports_a_clear_at_an_unchanged_size_and_is_throttled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interval: float
    ) -> None:
        """Past the event budget, a clear reports progress even at a size reported before, once per interval."""
        monkeypatch.setattr('pydantic_ai_harness.shell._persistent._PROGRESS_INTERVAL', interval)
        recorder = Recorder()
        await call_tool(
            [Shell[None](denied_commands=[], tools=['shell']), recorder],
            'shell',
            # The command runs until the first check past the budget; the wait's final drain checks once more.
            {'command': "head -c 20000 /dev/zero | tr '\\0' x; " + bounded_until('[ -e checked ]'), 'timeout': 30},
            workspace=_ClearedOnEverySize(tmp_path),
        )
        sizes = [event.log_bytes for event in recorder.events if isinstance(event, CommandProgressEvent)]
        if interval:
            assert len(sizes) == 1
        else:
            assert len(set(sizes)) < len(sizes)

    async def test_events_without_a_limit(self, tmp_path: Path) -> None:
        recorder = Recorder()
        output = await shell(
            tmp_path, {'command': 'echo hi', 'timeout': 60}, capabilities=[recorder], max_log_bytes=None
        )
        assert '"exit_code": 0' in output
        assert recorder.output == 'hi\n'
        assert not recorder.finished.truncated
        assert recorder.finished.line_count == 1

    async def test_chatty_shell_command_keeps_running(self, tmp_path: Path) -> None:
        output = await shell(
            tmp_path, {'command': CHATTY.format(redirect=''), 'mode': 'background'}, max_log_bytes=2000
        )
        group = int(output.split('kill -- -', 1)[1].split('`', 1)[0])
        try:
            await _wait_for_notice(_handle(output, 'Output'))
            assert '"exit_code": null' in _handle(output, 'Status').read_text(encoding='utf-8')
        finally:
            # Even when an assertion fails, so a failure does not leave the loop writing behind.
            os.killpg(group, signal.SIGTERM)

    @pytest.mark.parametrize(('redirect', 'log_name'), [('', 'stdout.log'), (' >&2', 'stderr.log')])
    async def test_background_logs_are_bounded(self, tmp_path: Path, redirect: str, log_name: str) -> None:
        toolset = Shell(max_log_bytes=2000).get_toolset()
        async with toolset:
            started = await toolset.start_command(run_context(tmp_path), CHATTY.format(redirect=redirect))
            command_id = started.rsplit('ID: ', 1)[1]
            try:
                await _wait_for_notice(tmp_path / '.pydantic-ai-harness' / 'shell' / command_id / log_name)
                assert 'exit code' not in await toolset.check_command(run_context(tmp_path), command_id)
            finally:
                stopped = await toolset.stop_command(run_context(tmp_path), command_id)
            assert '[exit code: 143]' in stopped
