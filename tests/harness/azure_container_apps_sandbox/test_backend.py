"""`AzureContainerAppsSandboxBackend` behavior the conformance suite does not reach, over the fake SDK."""

from __future__ import annotations

import os
import types
from pathlib import Path

import anyio
import pytest
from azure.containerapps.sandbox.models import ExecResult
from azure.core.exceptions import ResourceNotFoundError

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandboxBackend, _backend

from .fake_azure import FakeAzure, authentication_error, http_error

pytestmark = [
    pytest.mark.anyio(backends=['asyncio']),
    pytest.mark.skipif(os.name != 'posix', reason='the fake runs commands on a POSIX host'),
]

_BACKEND = 'pydantic_ai_harness.azure_container_apps_sandbox._backend'


def _ref(sandbox_id: str) -> WorkspaceRef:
    return WorkspaceRef(provider='azure-container-apps', id=sandbox_id)


class TestCreate:
    async def test_a_new_sandbox_gets_the_configured_options(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(
            cpu='2000m', memory='4096Mi', auto_suspend_seconds=900, auto_suspend_mode='Disk'
        )
        await backend.working_dir()
        assert backend.ref is not None
        assert fake_azure.sandboxes[backend.ref.id].create_kwargs == {
            'disk': 'ubuntu',
            'disk_id': None,
            'snapshot_id': None,
            'cpu': '2000m',
            'memory': '4096Mi',
            'auto_suspend_seconds': 900,
            'auto_suspend_mode': 'Disk',
        }
        await backend.aclose()

    @pytest.mark.parametrize(
        'expected',
        [
            {'disk': 'python', 'disk_id': None, 'snapshot_id': None},
            {'disk': None, 'disk_id': 'image-1', 'snapshot_id': None},
            {'disk': None, 'disk_id': None, 'snapshot_id': 'snap-1'},
        ],
    )
    async def test_one_image_source(self, fake_azure: FakeAzure, expected: dict[str, str | None]) -> None:
        backend = AzureContainerAppsSandboxBackend(
            disk=expected['disk'], disk_id=expected['disk_id'], snapshot_id=expected['snapshot_id']
        )
        sandbox = await backend.get_sandbox()
        create_kwargs = fake_azure.sandboxes[sandbox.sandbox_id].create_kwargs
        assert {key: create_kwargs[key] for key in expected} == expected
        await backend.aclose()

    def test_two_image_sources_are_refused(self) -> None:
        with pytest.raises(ValueError, match='at most one of'):
            AzureContainerAppsSandboxBackend(disk='ubuntu', snapshot_id='snap-1')

    @pytest.mark.parametrize('value', [0, True, 1.5])
    def test_auto_suspend_seconds_must_be_a_positive_integer(self, value: object) -> None:
        with pytest.raises(ValueError, match='auto_suspend_seconds'):
            AzureContainerAppsSandboxBackend(auto_suspend_seconds=value)  # pyright: ignore[reportArgumentType]

    async def test_a_refused_create_is_unavailable(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('create_sandbox', http_error(400, 'disk image "nope" not found'))
        with pytest.raises(WorkspaceUnavailableError, match='disk image "nope" not found'):
            await AzureContainerAppsSandboxBackend(disk='nope').get_sandbox()

    @pytest.mark.parametrize('status', [429, 503])
    async def test_a_transient_create_failure_propagates(self, fake_azure: FakeAzure, status: int) -> None:
        error = http_error(status, 'try again')
        fake_azure.fail('create_sandbox', error)
        with pytest.raises(type(error)) as raised:
            await AzureContainerAppsSandboxBackend().get_sandbox()
        assert raised.value is error

    async def test_rejected_credentials_name_the_role(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('create_sandbox', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend().get_sandbox()

    async def test_a_working_dir_that_cannot_be_made_is_an_error(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'file').write_bytes(b'')
        backend = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root / 'file' / 'work'))
        with pytest.raises(WorkspaceError, match='Could not create working_dir'):
            await backend.run(['true'])
        await backend.aclose()

    async def test_working_dir_is_made_in_a_new_sandbox(self, fake_azure: FakeAzure) -> None:
        directory = fake_azure.root / 'work' / 'tree'
        backend = AzureContainerAppsSandboxBackend(working_dir=str(directory))
        assert await backend.working_dir() == str(directory)
        assert directory.is_dir()
        await backend.aclose()


class TestAttach:
    def test_a_ref_from_another_provider_is_refused(self) -> None:
        with pytest.raises(ValueError):
            AzureContainerAppsSandboxBackend(ref=WorkspaceRef(provider='e2b', id='x'))

    def test_an_empty_ref_id_is_refused(self) -> None:
        with pytest.raises(ValueError, match='cannot be empty'):
            AzureContainerAppsSandboxBackend(ref=_ref(' '))

    @pytest.mark.parametrize('state', [None, 'Failed'])
    async def test_a_sandbox_that_cannot_run_is_unavailable(self, fake_azure: FakeAzure, state: str | None) -> None:
        sandbox_id = 'sbx-gone' if state is None else fake_azure.add(state)
        with pytest.raises(WorkspaceUnavailableError, match=sandbox_id):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()
        assert fake_azure.sandboxes.keys() == ({sandbox_id} if state else set())

    async def test_a_suspended_sandbox_resumes_and_again_after_it_idles(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = [1000.0]
        monkeypatch.setattr(f'{_BACKEND}.time', types.SimpleNamespace(monotonic=lambda: now[0]))
        sandbox_id = fake_azure.add('Suspended')
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id), auto_suspend_seconds=60)
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 1
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        now[0] += 59
        # Within the idle window nothing resumes it: the fake's suspended sandbox refuses the call.
        with pytest.raises(WorkspaceError, match='not running'):
            await backend.exists('/')
        now[0] += 61
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 2
        await backend.aclose()

    async def test_a_missing_working_dir_on_an_attached_sandbox(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add()), working_dir='/nonexistent/pydantic-ai')
        with pytest.raises(WorkspaceError, match='does not exist'):
            await backend.run(['true'])
        await backend.aclose()

    async def test_rejected_credentials_on_resume_name_the_role(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('ensure_running', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add())).get_sandbox()

    async def test_a_missing_working_dir_cannot_be_resolved(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add()), working_dir='/nonexistent/pydantic-ai')
        with pytest.raises(WorkspaceError, match='Could not determine the working directory'):
            await backend.working_dir()
        await backend.aclose()


class TestClient:
    async def test_the_environment_names_the_group_and_its_client_closes(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        [group] = fake_azure.groups
        assert (group.endpoint, group.settings) == (
            'https://management.westeurope.azuredevcompute.io',
            {'subscription_id': 'subscription', 'resource_group': 'group', 'sandbox_group': 'sandboxes'},
        )
        await backend.aclose()
        assert group.closed and fake_azure.credentials[0].closed
        # A later operation opens a new client and attaches to the same sandbox.
        ref = backend.ref
        await backend.get_sandbox()
        assert len(fake_azure.groups) == 2 and backend.ref == ref
        await backend.aclose()

    async def test_an_endpoint_replaces_the_region(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv('AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT', 'https://sandboxes.example')
        monkeypatch.delenv('AZURE_CONTAINERAPPS_SANDBOX_REGION')
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        assert fake_azure.groups[0].endpoint == 'https://sandboxes.example'
        await backend.aclose()

    async def test_a_missing_variable_is_named(self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('AZURE_CONTAINERAPPS_SANDBOX_GROUP')
        with pytest.raises(WorkspaceUnavailableError, match='AZURE_CONTAINERAPPS_SANDBOX_GROUP'):
            await AzureContainerAppsSandboxBackend().get_sandbox()

    async def test_a_client_that_cannot_be_built_closes_its_credential(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('SandboxGroupClient', ValueError('bad endpoint'))
        with pytest.raises(ValueError, match='bad endpoint'):
            await AzureContainerAppsSandboxBackend().get_sandbox()
        assert [credential.closed for credential in fake_azure.credentials] == [True]

    async def test_a_passed_client_is_left_open(self, fake_azure: FakeAzure) -> None:
        group = fake_azure.group()
        backend = AzureContainerAppsSandboxBackend(client=group)
        await backend.get_sandbox()
        await backend.aclose()
        assert not group.closed and fake_azure.credentials == []

    async def test_rejected_credentials_mid_run_name_the_role(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('exec', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await backend.run(['true'])
        await backend.aclose()

    async def test_closing_twice_at_once_closes_the_client_once(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(backend.aclose)
            tasks.start_soon(backend.aclose)
        assert [group.closed for group in fake_azure.groups] == [True]

    async def test_a_failing_close_is_logged(self, fake_azure: FakeAzure, caplog: pytest.LogCaptureFixture) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('close', RuntimeError('connection reset'))
        await backend.aclose()
        assert 'connection reset' in caplog.text and fake_azure.credentials[0].closed

    async def test_a_close_that_hangs_is_abandoned_and_logged(
        self, fake_azure: FakeAzure, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        monkeypatch.setattr(_backend, '_TEARDOWN_TIMEOUT', 0.05)
        monkeypatch.setattr(fake_azure.credentials[0], 'close', anyio.sleep_forever)
        await backend.aclose()
        assert 'did not complete within 0.05s' in caplog.text

    async def test_closing_during_an_operation_waits_for_it(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        release = fake_azure.root / 'release'

        async def command() -> None:
            await backend.run(f'while [ ! -e {release} ]; do sleep 0.05; done', shell=True)

        async with anyio.create_task_group() as group:
            group.start_soon(command)
            await anyio.wait_all_tasks_blocked()
            await backend.aclose()
            assert not fake_azure.groups[0].closed
            release.write_bytes(b'')
        assert fake_azure.groups[0].closed

    async def test_trio_is_refused(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()

        async def operate() -> None:
            await backend.get_sandbox()

        with pytest.raises(UserError, match='asyncio'):
            await anyio.to_thread.run_sync(lambda: anyio.run(operate, backend='trio'))


class TestCommands:
    async def test_env_layers_the_command_s_over_the_backend_s(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(env={'A': 'backend', 'B': 'backend'})
        result = await backend.run('printf %s-%s "$A" "$B"', shell=True, env={'B': 'command'})
        assert result.stdout == 'backend-command'
        await backend.aclose()

    async def test_an_image_without_setsid_is_refused_before_the_command_starts(
        self, fake_azure: FakeAzure, tmp_path: Path
    ) -> None:
        # The launcher checks for `setsid` with shell builtins alone, so an empty `PATH` stands in for the image.
        tools = tmp_path / 'bin'
        tools.mkdir()
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.path = str(tools)
        with pytest.raises(WorkspaceError, match='no `setsid`'):
            await backend.run('touch started', shell=True)
        assert not (fake_azure.root / 'started').exists()
        await backend.aclose()

    async def test_a_timeout_keeps_the_tail_of_the_output(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(WorkspaceTimeoutError) as raised:
            await backend.run('printf started; printf oops >&2; sleep 30', shell=True, timeout=1)
        assert (raised.value.stdout, raised.value.stderr) == ('started', 'oops')
        await backend.aclose()

    async def test_output_over_the_limit_is_refused_with_a_preview(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._MAX_OUTPUT_BYTES', 100)
        monkeypatch.setattr(f'{_BACKEND}._OUTPUT_PREVIEW_BYTES', 10)
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(WorkspaceOutputLimitError) as raised:
            await backend.run('head -c 200 /dev/zero | tr "\\0" x', shell=True)
        assert (raised.value.limit, raised.value.stdout, raised.value.stderr) == (100, 'x' * 10, '')
        await backend.aclose()

    @pytest.mark.skipif(not Path('/proc/self/cmdline').exists(), reason='finds its job directory through /proc')
    @pytest.mark.parametrize(
        ('change', 'message'),
        [
            # The status is moved into a directory named like it, so it reads as missing.
            ('mkdir "$D/rc"', 'not a number'),
            ('rm -rf -- "$D"', 'result is lost'),
        ],
    )
    async def test_a_command_that_damages_its_own_output_directory(
        self, fake_azure: FakeAzure, change: str, message: str
    ) -> None:
        # The command's parent is the job shell, whose arguments name the directory its output is kept in.
        find = "D=$(tr '\\0' '\\n' < /proc/$PPID/cmdline | grep '^/tmp/pydantic-ai-'); "
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(WorkspaceError, match=message):
            await backend.run(find + change, shell=True)
        await backend.aclose()

    async def test_a_command_still_running_is_waited_for_again(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        result = await backend.run('sleep 0.3; echo finished', shell=True)
        assert result.stdout == 'finished\n'
        await backend.aclose()

    async def test_an_unexpected_answer_while_waiting_is_an_error(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        async def tampered(command: str, **kwargs: object) -> ExecResult:
            if 'echo running' in command:
                return ExecResult(exit_code=0, stdout='what?\n', stderr='', execution_time_ms=0)
            return await real_exec(command, **kwargs)  # pyright: ignore[reportArgumentType]

        monkeypatch.setattr(sandbox, 'exec', tampered)
        with pytest.raises(WorkspaceError, match='Unexpected answer'):
            await backend.run(['true'])
        await backend.aclose()

    async def test_a_sandbox_deleted_mid_command_is_unavailable(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        fake_azure.sandboxes.pop(sandbox.sandbox_id)
        with pytest.raises(WorkspaceUnavailableError, match=sandbox.sandbox_id):
            await backend.run(['true'])
        await backend.aclose()

    async def test_a_refused_exec_is_a_workspace_error_and_throttling_propagates(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('exec', http_error(400, 'bad request'))
        with pytest.raises(WorkspaceError, match='bad request'):
            await backend.run(['true'])
        throttled = http_error(429, 'slow down')
        fake_azure.fail('exec', throttled)
        with pytest.raises(type(throttled)) as raised:
            await backend.run(['true'])
        assert raised.value is throttled
        await backend.aclose()


class TestFiles:
    async def test_a_missing_path_on_a_running_sandbox_is_file_not_found(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(FileNotFoundError):
            await backend.read_bytes(str(fake_azure.root / 'missing'))
        await backend.aclose()

    async def test_an_empty_file_reads_as_empty(self, fake_azure: FakeAzure) -> None:
        # The file API reports no file type, so an empty file is told from a FIFO or a device by the shell.
        (fake_azure.root / 'empty').write_bytes(b'')
        backend = AzureContainerAppsSandboxBackend()
        assert await backend.read_bytes(str(fake_azure.root / 'empty')) == b''
        await backend.aclose()

    async def test_reading_a_device_is_an_os_error(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(OSError, match='Not a regular file'):
            await backend.read_bytes('/dev/zero')
        await backend.aclose()

    async def test_a_write_through_a_dangling_link_creates_its_target(self, fake_azure: FakeAzure) -> None:
        # The file API refuses every symlink; a local write through a dangling one creates the file it names.
        (fake_azure.root / 'link').symlink_to(fake_azure.root / 'new' / 'target')
        backend = AzureContainerAppsSandboxBackend()
        await backend.write_bytes(str(fake_azure.root / 'link'), b'data')
        assert (fake_azure.root / 'new' / 'target').read_bytes() == b'data'
        assert (fake_azure.root / 'link').is_symlink()
        await backend.aclose()

    async def test_a_failed_write_through_a_link_names_the_link(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'file').write_bytes(b'')
        link = fake_azure.root / 'link'
        link.symlink_to(fake_azure.root / 'file' / 'child')
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(NotADirectoryError) as raised:
            await backend.write_bytes(str(link), b'data')
        assert repr(str(link)) in str(raised.value)
        await backend.aclose()

    async def test_writing_a_fifo_is_an_os_error(self, fake_azure: FakeAzure) -> None:
        # The service drops the connection; only the shell can say why.
        os.mkfifo(fake_azure.root / 'fifo')
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(OSError, match='Not a regular file'):
            await backend.write_bytes(str(fake_azure.root / 'fifo'), b'data')
        await backend.aclose()

    @pytest.mark.skipif(not Path('/proc/1/status').exists(), reason='removes from procfs, which refuses it')
    async def test_a_path_that_cannot_be_removed_is_an_error(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(WorkspaceError, match='Could not remove'):
            await backend.remove('/proc/1/status')
        await backend.aclose()

    async def test_a_write_to_a_symlink_loop_is_an_os_error(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'a').symlink_to(fake_azure.root / 'b')
        (fake_azure.root / 'b').symlink_to(fake_azure.root / 'a')
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(OSError, match='too many levels of symbolic links'):
            await backend.write_bytes(str(fake_azure.root / 'a'), b'data')
        await backend.aclose()

    async def test_a_404_from_a_deleted_sandbox_is_unavailable(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        fake_azure.fail('stat_file', ResourceNotFoundError(message='sandbox not found'))
        fake_azure.sandboxes.pop(sandbox.sandbox_id)
        with pytest.raises(WorkspaceUnavailableError):
            await backend.stat('/')
        await backend.aclose()

    async def test_a_failed_existence_probe_counts_as_running(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('get', RuntimeError('probe failed'))
        with pytest.raises(FileNotFoundError):
            await backend.stat(str(fake_azure.root / 'missing'))
        await backend.aclose()

    async def test_a_symlink_loop_is_an_os_error(self, fake_azure: FakeAzure) -> None:
        loop = fake_azure.root / 'loop'
        loop.symlink_to('loop')
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(OSError, match='symbolic links'):
            await backend.stat(str(loop))
        await backend.aclose()

    async def test_a_refusal_without_a_path_error_is_a_workspace_error(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('write_file', http_error(413, 'payload too large'))
        with pytest.raises(WorkspaceError, match='payload too large'):
            await backend.write_bytes(str(fake_azure.root / 'big'), b'x')
        await backend.aclose()


def test_output_that_is_not_base64_reads_as_empty() -> None:
    # A job's output files can be read while it is still writing them.
    assert _backend._decode_tails('aGk=\nnot base64!') == ('hi', '')  # pyright: ignore[reportPrivateUsage]
