"""`Coder`, `Shell`, and `ToolOutputLimits` on a real `WindowsWorkspace`, which the `test-windows-workspace` CI job runs."""

from __future__ import annotations

import ctypes
import errno
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent, RunContext
from pydantic_ai.capabilities import WindowsWorkspace
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import Workspace
from pydantic_ai.workspaces.windows import WindowsWorkspaceBackend
from pydantic_ai_harness import Coder
from pydantic_ai_harness.file_system import FileSystem
from pydantic_ai_harness.freehand import Freehand
from pydantic_ai_harness.shell import Shell, ShellToolset
from pydantic_ai_harness.shell._jobs import JobClaimedError
from pydantic_ai_harness.tool_output_limits import Band, Spill, ToolOutputLimits, WorkspaceOverflowStore

from .._tool_calls import call_tool, call_tools

windows_only = pytest.mark.skipif(sys.platform != 'win32', reason='runs PowerShell')


def _accounts(path: Path) -> set[str]:
    """The accounts `path`'s ACL names."""
    acl = subprocess.run(['icacls', str(path)], check=True, capture_output=True, text=True).stdout
    entries = acl.replace(str(path), '').splitlines()
    return {entry.split(':(')[0].strip().split('\\')[-1] for entry in entries if ':(' in entry}


_PRIVATE = {'SYSTEM', 'Administrators', 'OWNER RIGHTS'}


def _let_users_read(path: Path) -> None:
    subprocess.run(['icacls', str(path), '/grant', '*S-1-5-32-545:(OI)(CI)R'], check=True, capture_output=True)
    assert 'Users' in _accounts(path)


class _CountsRefusals(WindowsWorkspaceBackend):
    """Counts the reads Windows refuses, and calls `on_refusal` after each, so a test can release what refused it."""

    def __init__(self, working_dir: Path, on_refusal: Callable[[], None]) -> None:
        super().__init__(working_dir)
        self.on_refusal = on_refusal
        self.refusals = 0

    async def read_bytes(self, path: str) -> bytes:
        try:
            return await super().read_bytes(path)
        except PermissionError:
            self.refusals += 1
            self.on_refusal()
            raise


@windows_only
class TestShellOnWindows:
    @pytest.fixture(autouse=True)
    def project(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        monkeypatch.chdir(tmp_path)
        return tmp_path

    async def test_coder_works_in_a_windows_workspace(self, project: Path) -> None:
        (project / 'app.py').write_bytes(b'def main():\n    pass\n')
        results = await call_tools(
            [Coder[None](repo_context=False, sub_agents=False), WindowsWorkspace[None](project)],
            [
                ('shell', {'command': "Write-Output 'héllo'; Write-Error oops; cmd /c exit 3"}),
                ('shell', {'command': 'Start-Sleep 30', 'mode': 'background'}),
                ('grep', {'pattern': 'def main'}),
                ('read_file', {'path': 'app.py'}),
            ],
        )
        assert 'héllo' in results[0] and 'oops' in results[0] and '"exit_code": 3}' in results[0]
        assert "stop.ps1'` to stop" in results[1] and '"exit_code": null}' in results[1]
        assert results[2] == '[1 matching line in 1 file]\napp.py:1:def main():'
        assert results[3].startswith('[app.py | 2 lines]')

    @pytest.mark.parametrize('command, code', [('exit 3', 3), ("throw 'boom'", 1)])
    async def test_a_failing_foreground_command_reports_its_exit_code(
        self, project: Path, command: str, code: int
    ) -> None:
        """The exit code comes from the launcher's own exit status, so a failing command is never reported as a pass."""
        output = await call_tool(
            [Shell[None](tools=['shell']), WindowsWorkspace[None](project)], 'shell', {'command': command}
        )
        assert output.endswith(f'"exit_code": {code}}}')

    async def test_typographic_quotes_in_the_command_and_the_workspace_path_stay_in_the_job(
        self, project: Path
    ) -> None:
        """PowerShell ends a single-quoted string at a typographic single quote too, so the launcher doubles those."""
        root = project / 'it\u2019s \u2018a\u201a\u201b'
        root.mkdir()
        output = await call_tool(
            [Shell[None](tools=['shell']), WindowsWorkspace[None](root)],
            'shell',
            {'command': 'Write-Output (([int[]][char[]]"\u2018\u2019\u201a\u201b") -join \',\'); exit 3'},
        )
        assert '8216,8217,8218,8219' in output and output.endswith('"exit_code": 3}')

    async def test_a_foreground_command_still_running_at_the_timeout_reports_no_exit_code(self, project: Path) -> None:
        output = await call_tool(
            [Shell[None](tools=['shell']), WindowsWorkspace[None](project)],
            'shell',
            {'command': 'Start-Sleep -Seconds 5', 'timeout': 0.5},
        )
        assert output.endswith('"exit_code": null}')

    async def test_a_foreground_command_cannot_replace_the_supervisor_script(self, project: Path) -> None:
        """The launcher holds the job's scripts open while it waits, so the command cannot swap the supervisor."""
        command = (
            '$f = Get-ChildItem -Path .pydantic-ai-harness/shell -Recurse -Filter supervisor.ps1 | Select-Object -First 1; '
            "if (-not $f) { 'missing' } else { "
            "try { Set-Content -LiteralPath $f.FullName -Value 'exit 0' -ErrorAction Stop; 'swapped' } catch { 'refused' } }"
        )
        output = await call_tool(
            [Shell[None](tools=['shell']), WindowsWorkspace[None](project)], 'shell', {'command': command}
        )
        assert 'refused' in output and 'swapped' not in output and 'missing' not in output

    async def test_working_dir_brings_a_windows_workspace(self, project: Path) -> None:
        (project / 'app.py').write_bytes(b'x = 1\n')
        results = await call_tools(
            [Coder[None](working_dir=project, repo_context=False, sub_agents=False)],
            [('shell', {'command': 'Get-Content app.py'}), ('read_file', {'path': 'app.py'})],
        )
        assert 'x = 1' in results[0]
        assert results[1].startswith('[app.py |') and 'x = 1' in results[1]

    async def test_file_limits_need_posix(self, project: Path) -> None:
        shell = Shell[None](tools=['start_command'], max_file_bytes=1000)
        result = await call_tool(
            [shell, WindowsWorkspace[None](project)], 'start_command', {'command': 'Write-Output hi'}
        )
        assert 'needs a POSIX workspace' in result

    async def test_a_job_directory_is_owner_only(self, project: Path) -> None:
        shell = Shell[None](tools=['start_command'])
        workspace = WindowsWorkspace[None](project)
        started = await call_tool([shell, workspace], 'start_command', {'command': 'Write-Output hi'})
        assert 'ID: ' in started, started
        directory = project / '.pydantic-ai-harness' / 'shell' / started.rsplit('ID: ', 1)[1].strip()
        script = (
            f"$acl = Get-Acl -LiteralPath '{directory}'; "
            '[Console]::Out.Write("$($acl.AreAccessRulesProtected) $(@($acl.Access).Count)")'
        )
        result = await call_tool([Shell[None](tools=['shell']), workspace], 'shell', {'command': script})
        assert 'True 1' in result

    async def test_a_retried_launch_without_a_handle_fails_the_call(
        self, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A claimed job directory without a handle fails the call, and the command is not started again."""
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._CLAIM_READS', 1)
        toolset = ShellToolset[None](
            allowed_commands=[],
            denied_commands=[],
            denied_operators=[],
            default_timeout=10,
            max_output_chars=50_000,
            persist_cwd=False,
            allow_interactive=False,
        )
        ctx = RunContext[None](
            deps=None,
            model=TestModel(),
            usage=RunUsage(),
            prompt=None,
            messages=[],
            run_step=0,
            workspace=Workspace(WindowsWorkspaceBackend(project)),
            run_id='durable-run',
            tool_call_id='launch-1',
        )
        started = await toolset.start_command(ctx, 'Write-Output hi')
        directory = project / '.pydantic-ai-harness' / 'shell' / started.rsplit('ID: ', 1)[1].strip()
        # Without a handle, the claimed directory is a launch still in flight, or one whose reply was lost.
        (directory / 'handle').unlink()
        with pytest.raises(JobClaimedError, match='is claimed by an earlier launch of this tool call that recorded no'):
            await toolset.start_command(ctx, 'Write-Output hi')

    async def test_the_wrapper_reads_its_script_from_the_job_directory(self, project: Path) -> None:
        """Antivirus software flags an `-EncodedCommand` launch, so no script goes on the wrapper's command line."""
        shell = Shell[None](tools=['start_command', 'stop_command'])
        workspace = WindowsWorkspace[None](project)
        started = await call_tool([shell, workspace], 'start_command', {'command': 'Start-Sleep 600'})
        assert 'ID: ' in started, started
        command_id = started.rsplit('ID: ', 1)[1].strip()
        pid = (project / '.pydantic-ai-harness' / 'shell' / command_id / 'handle').read_text().split()[0]
        script = f"[Console]::Out.Write((Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine)"
        try:
            line = await call_tool([Shell[None](tools=['shell']), workspace], 'shell', {'command': script})
        finally:
            await call_tool([shell, workspace], 'stop_command', {'command_id': command_id})
        assert 'supervisor.ps1' in line and 'EncodedCommand' not in line, line

    @pytest.mark.parametrize(
        ('path', 'protected', 'error'),
        [
            ('.env::$DATA', '.env', 'NTFS stream names are not supported'),
            ('server.key.', 'server.key', 'names ending in a dot or a space are not supported'),
        ],
    )
    async def test_an_alias_does_not_reach_a_protected_file(
        self, project: Path, path: str, protected: str, error: str
    ) -> None:
        result = await call_tool(
            [FileSystem[None](tools=['write_file']), WindowsWorkspace[None](project)],
            'write_file',
            {'path': path, 'content': 'SECRET=1'},
        )
        assert error in result
        assert not (project / protected).exists()

    async def test_a_log_past_max_log_bytes_is_cleared(self, project: Path) -> None:
        shell = Shell[None](tools=['start_command', 'check_command'], max_log_bytes=1000)
        workspace = WindowsWorkspace[None](project)
        started = await call_tool([shell, workspace], 'start_command', {'command': "[Console]::Out.Write('x' * 5000)"})
        assert 'ID: ' in started, started
        check: dict[str, object] = {'command_id': started.rsplit('ID: ', 1)[1].strip()}
        with anyio.fail_after(60):
            while '[status: running]' in (checked := await call_tool([shell, workspace], 'check_command', check)):
                await anyio.sleep(0.5)  # pragma: lax no cover - depends on how fast PowerShell starts
        assert '[Log exceeded max_log_bytes=1000; earlier output was cleared.]' in checked
        assert 'x' * 1000 not in checked

    async def test_the_stop_command_the_model_is_given_publishes_the_status(self, project: Path) -> None:
        """`taskkill /F` gives the wrapper no chance to publish, so the stop script publishes for it."""
        shell = Shell[None](tools=['shell'])
        workspace = WindowsWorkspace[None](project)
        started = await call_tool([shell, workspace], 'shell', {'command': 'Start-Sleep 600', 'mode': 'background'})
        stop, status, pid = (
            re.search(pattern, started) for pattern in (r'use `(.+?)` to stop', r'Status: (.+)', r'PID: (\d+)')
        )
        assert stop is not None and status is not None and pid is not None, started
        await call_tool([shell, workspace], 'shell', {'command': stop.group(1)})
        assert json.loads(Path(status.group(1).strip()).read_text(encoding='utf-8'))['exit_code'] == 1
        alive = await call_tool([shell, workspace], 'shell', {'command': f'Get-Process -Id {pid.group(1)} | Out-Null'})
        assert '"exit_code": 0}' not in alive

    async def test_stop_leaves_a_reused_pid_alone(self, project: Path) -> None:
        """A wrapper that died without its status leaves its PID free; `stop_command` must not kill what reuses it."""
        shell = Shell[None](tools=['start_command', 'stop_command'])
        workspace = WindowsWorkspace[None](project)
        started = await call_tool([shell, workspace], 'start_command', {'command': 'Start-Sleep 600'})
        assert 'ID: ' in started, started
        command_id = started.rsplit('ID: ', 1)[1].strip()
        directory = project / '.pydantic-ai-harness' / 'shell' / command_id
        pid = int((directory / 'handle').read_text().split()[0])
        # As if Windows had given the wrapper's PID to a process started at another time.
        (directory / 'wrapper.started').write_text('1')
        try:
            stopped = await call_tool([shell, workspace], 'stop_command', {'command_id': command_id})
            assert '[stopped]' in stopped
            alive = await call_tool(
                [Shell[None](tools=['shell']), workspace], 'shell', {'command': f'Get-Process -Id {pid} | Out-Null'}
            )
            assert '"exit_code": 0}' in alive
        finally:
            await anyio.run_process(['taskkill', '/T', '/F', '/PID', str(pid)], check=False)

    @pytest.mark.parametrize(('released', 'refusals'), [(True, 1), (False, 3)], ids=['released', 'held'])
    async def test_a_status_held_open_for_delete_is_read_again(
        self, project: Path, monkeypatch: pytest.MonkeyPatch, released: bool, refusals: int
    ) -> None:
        """`Move-Item -Force` holds `status.json` open for `DELETE` while it replaces it, and Windows refuses an open
        that does not share delete meanwhile: the read is tried again, and the refusal raised once it outlasts them."""
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._STATUS_READ_ATTEMPTS', 3)
        monkeypatch.setattr('pydantic_ai_harness.shell._jobs._STATUS_READ_DELAY', 0)
        shell = Shell[None](tools=['start_command', 'check_command', 'stop_command'])
        started = await call_tool(
            [shell, WindowsWorkspace[None](project)], 'start_command', {'command': 'Start-Sleep 600'}
        )
        assert 'ID: ' in started, started
        command_id = started.rsplit('ID: ', 1)[1].strip()
        check: dict[str, object] = {'command_id': command_id}
        status = project / '.pydantic-ai-harness' / 'shell' / command_id / 'status.json'
        # Read with `getattr` because `WinDLL` exists only on Windows; it is a `CDLL` subclass.
        win_dll: type[ctypes.CDLL] = getattr(ctypes, 'WinDLL')
        kernel32 = win_dll('kernel32')
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CreateFileW.argtypes = (
            ctypes.c_wchar_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
        )
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        # `DELETE`, `FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`, `OPEN_EXISTING`, `INVALID_HANDLE_VALUE`.
        delete, share_all, open_existing, invalid_handle = 0x10000, 0x7, 3, ctypes.c_void_p(-1).value
        handle = kernel32.CreateFileW(str(status), delete, share_all, None, open_existing, 0, None)
        held = [handle]

        def release() -> None:
            if released:
                kernel32.CloseHandle(held.pop())

        backend = _CountsRefusals(project, release)
        try:
            assert handle not in (None, invalid_handle)
            checked = await call_tool([shell], 'check_command', check, workspace=backend)
        finally:
            for open_handle in held:
                kernel32.CloseHandle(open_handle)
            stopped = await call_tool([shell], 'stop_command', check, workspace=backend)
        assert backend.refusals == refusals
        assert ('[status: running]' if released else '[Errno 13] Permission denied') in checked, checked
        assert '[stopped]' in stopped

    async def test_stopping_a_background_command_ends_its_tree(self, project: Path) -> None:
        shell = Shell[None](tools=['start_command', 'check_command', 'stop_command'])
        workspace = WindowsWorkspace[None](project)
        started = await call_tool(
            [shell, workspace],
            'start_command',
            {'command': "Write-Output started; [Console]::Error.WriteLine('err'); Start-Sleep 600"},
        )
        assert 'ID: ' in started, started
        command_id = started.rsplit('ID: ', 1)[1].strip()
        check: dict[str, object] = {'command_id': command_id}
        with anyio.fail_after(60):
            while '[stderr]\nerr' not in (checked := await call_tool([shell, workspace], 'check_command', check)):
                await anyio.sleep(0.5)  # pragma: lax no cover - depends on how fast PowerShell starts
        assert '[stdout]\nstarted' in checked and '[status: running]' in checked
        stopped = await call_tool([shell, workspace], 'stop_command', check)
        assert '[stdout]\nstarted' in stopped and '[stopped]' in stopped and '[exit code: 1]' in stopped


@pytest.mark.skipif(sys.platform != 'win32', reason='runs against WindowsWorkspaceBackend')
class TestToolOutputLimitsOnWindows:
    @staticmethod
    def _tool_returns(messages: Sequence[ModelMessage], tool_name: str) -> list[ToolReturnPart]:
        return [
            part
            for message in messages
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == tool_name
        ]

    async def test_real_windows_workspace_spill_and_read_back_with_filesystem(self, tmp_path: Path) -> None:
        work = tmp_path / 'work'
        work.mkdir()
        payload = '\n'.join(f'line {i}' for i in range(500))

        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            if read := self._tool_returns(messages, 'read_file'):
                return ModelResponse(parts=[TextPart(str(read[0].content))])
            if spilled := self._tool_returns(messages, 'big_tool'):
                assert spilled[0].metadata is not None
                handle = spilled[0].metadata['overflow_handle']
                return ModelResponse(parts=[ToolCallPart('read_file', {'path': handle})])
            return ModelResponse(parts=[ToolCallPart('big_tool', {})])

        agent = Agent(
            FunctionModel(respond),
            capabilities=[
                ToolOutputLimits(bands=[Band(over=100, action=Spill())]),
                FileSystem(),
                WindowsWorkspace(work),
            ],
        )

        @agent.tool_plain
        def big_tool() -> str:
            return payload

        result = await agent.run('go')

        [spilled] = self._tool_returns(result.all_messages(), 'big_tool')
        assert spilled.metadata is not None
        handle = spilled.metadata['overflow_handle']
        assert handle.startswith(f'{work.resolve()}\\.pydantic-ai-harness\\tool-output\\')
        assert Path(handle).read_text(encoding='utf-8') == payload
        assert 'line 100' in result.output
        assert 'Tool output too large' not in result.output
        assert await WorkspaceOverflowStore().read(Workspace(WindowsWorkspaceBackend(work)), handle) == payload.encode()

    async def test_spills_are_owner_only(self, tmp_path: Path) -> None:
        """A spill doesn't inherit the working directory's ACL, and one from an earlier release loses what it inherited."""
        _let_users_read(tmp_path)
        old = tmp_path / '.pydantic-ai-harness' / 'tool-output' / 'run' / 'call.0'
        old.parent.mkdir(parents=True)
        old.write_bytes(b'old')
        assert 'Users' in _accounts(old)

        workspace = Workspace(WindowsWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        new = Path(await store.write(workspace, 'run/call.1', b'new'))

        for path in (old, new, *new.parents[:3]):
            assert _accounts(path) == _PRIVATE, path
        assert await store.read(workspace, 'run/call.0') == b'old'
        assert await store.read(workspace, str(new)) == b'new'

    @pytest.mark.parametrize('owned', ['.pydantic-ai-harness', '.pydantic-ai-harness/tool-output'])
    async def test_a_directory_another_account_owns_is_refused(self, tmp_path: Path, owned: str) -> None:
        directory = tmp_path / owned
        directory.mkdir(parents=True)
        subprocess.run(['icacls', str(directory), '/setowner', '*S-1-5-19'], check=True, capture_output=True)
        with pytest.raises(PermissionError, match='not owned by the current user'):
            await WorkspaceOverflowStore().write(Workspace(WindowsWorkspaceBackend(tmp_path)), 'run/call.0', b'data')
        assert not list(directory.rglob('call.0'))

    async def test_a_junction_below_the_store_directory_is_refused(self, tmp_path: Path) -> None:
        other = tmp_path / '.pydantic-ai-harness' / 'tool-output' / 'other'
        other.mkdir(parents=True)
        link = other.with_name('run')
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(other)], check=True, capture_output=True)
        with pytest.raises(PermissionError, match='symbolic link or junction'):
            await WorkspaceOverflowStore().write(Workspace(WindowsWorkspaceBackend(tmp_path)), 'run/call.0', b'data')
        assert not list(other.iterdir())

    async def test_a_filesystem_without_acls_still_takes_spills(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(directory: Path) -> None:
            raise OSError(errno.ENOTSUP, 'no ACLs', str(directory))

        monkeypatch.setattr('pydantic_ai_harness._workspace.make_directory_private', refuse)
        workspace = Workspace(WindowsWorkspaceBackend(tmp_path))
        store = WorkspaceOverflowStore()
        assert await store.read(workspace, await store.write(workspace, 'run/call.0', b'data')) == b'data'


@windows_only
async def test_the_freehand_transcript_is_owner_only(tmp_path: Path) -> None:
    _let_users_read(tmp_path)
    agent = Agent(TestModel(call_tools=[]), capabilities=[WindowsWorkspace(tmp_path), Freehand()])
    await agent.run('hi', conversation_id='conv')
    [transcript] = tmp_path.glob('.pydantic-ai-harness/freehand/*/transcript.json')
    assert b'hi' in transcript.read_bytes()
    for path in (transcript, *transcript.parents[:3]):
        assert _accounts(path) == _PRIVATE, path
