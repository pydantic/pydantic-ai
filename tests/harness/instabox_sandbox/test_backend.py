"""Unit tests for `InstaboxSandboxBackend` and `destroy_machine`."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any

import anyio
import httpx
import instabox
import pytest

from pydantic_ai.workspaces import (
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.instabox_sandbox import InstaboxSandboxBackend
from pydantic_ai_harness.instabox_sandbox._backend import (
    _sdk_timeout,  # pyright: ignore[reportPrivateUsage]
    destroy_machine,
)

from .fake_instabox import FakeInstabox

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
]


@pytest.mark.parametrize(
    ('kwargs', 'exc_type', 'match'),
    [
        ({'ref': WorkspaceRef(provider='boxd', id='m_1')}, ValueError, "expected 'instabox'"),
        ({'ref': WorkspaceRef(provider='instabox', id='   ')}, ValueError, 'ref id cannot be empty'),
        ({'template': 'agent-browser', 'snapshot_id': 'snap_1'}, ValueError, 'not both'),
        ({'working_dir': 'relative/path'}, ValueError, 'must be an absolute workspace path'),
        ({'vcpus': 0}, ValueError, 'vcpus must be an integer of at least 1'),
        ({'vcpus': True}, ValueError, 'vcpus must be an integer of at least 1'),
        ({'mem_mib': 0}, ValueError, 'mem_mib must be an integer of at least 1'),
        ({'persistent_disk_gib': 0}, ValueError, 'persistent_disk_gib must be an integer of at least 1'),
        ({'auto_suspend_after_seconds': -1}, ValueError, 'auto_suspend_after_seconds must be an integer of at least 0'),
        ({'delete_after_seconds': 0}, ValueError, 'delete_after_seconds must be an integer of at least 1'),
        ({'metadata': {'k': 1}}, TypeError, 'metadata keys and values must be strings'),
        ({'env': {'PORT': 8080}}, TypeError, 'env'),
        ({'env': {'BAD=KEY': 'v'}}, ValueError, 'env'),
        ({'env': {'KEY': 'nul\x00val'}}, ValueError, 'env'),
    ],
)
def test_eager_init_validation(kwargs: dict[str, Any], exc_type: type[Exception], match: str) -> None:
    with pytest.raises(exc_type, match=match):
        InstaboxSandboxBackend(**kwargs)


def test_sdk_timeout_clamping() -> None:
    assert _sdk_timeout(None) == 600
    assert _sdk_timeout(0.05) == 1
    assert _sdk_timeout(1.2) == 2
    assert _sdk_timeout(600.0) == 600
    assert _sdk_timeout(1200.0) == 600


async def test_lazy_creation_does_no_io_and_forwards_options(host: FakeInstabox, tmp_path: Path) -> None:
    workdir = str(tmp_path.resolve() / 'work')
    backend = InstaboxSandboxBackend(
        template='agent-browser@1',
        vcpus=4,
        mem_mib=8192,
        persistent_disk_gib=50,
        org_id='org_abc',
        metadata={'env': 'test'},
        auto_suspend_after_seconds=300,
        delete_after_seconds=3600,
        gpu='l4',
        working_dir=workdir,
        env={'BASE': 'from-backend'},
    )
    assert backend.ref is None
    assert not host.clients and not host.create_names

    machine = await backend.get_sandbox()
    assert backend.ref == WorkspaceRef(provider='instabox', id=machine.id)
    assert machine.template_id == 'agent-browser@1'
    assert host.only.create_kwargs == {
        'template': 'agent-browser@1',
        'snapshot_id': None,
        'vcpus': 4,
        'mem_mib': 8192,
        'persistent_disk_gib': 50,
        'metadata': {'env': 'test'},
        'org_id': 'org_abc',
        'auto_suspend_after_seconds': 300,
        'delete_after_seconds': 3600,
        'gpu': 'l4',
    }
    assert await backend.working_dir() == workdir
    result = await backend.run(['sh', '-c', 'printf "%s:%s" "$BASE" "$EXTRA"'], env={'EXTRA': 'from-call'})
    assert result.stdout == 'from-backend:from-call'
    await backend.aclose()
    assert [c.closed for c in host.clients] == [True]


async def test_attach_by_name_normalizes_ref_to_machine_id_and_resumes_paused(host: FakeInstabox) -> None:
    machine = host.add(name='my-box', state='suspended', ready=False)
    backend = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id='my-box'))
    result = await backend.run(['printf', 'awake'])
    assert result.stdout == 'awake'
    assert backend.ref == WorkspaceRef(provider='instabox', id=machine.id)
    assert machine.state == 'running' and machine.resumes == 1
    assert not host.create_names
    await backend.aclose()


async def test_attach_refuses_deleted_deleting_and_error_states(host: FakeInstabox) -> None:
    for state in ('deleted', 'deleting', 'error'):
        host.hide_deleted = False
        err_info = (
            instabox.ErrorInfo(
                code='boot_failed', message='disk failed', request_id='req_1', retryable=False, operation_id=None
            )
            if state == 'error'
            else None
        )
        machine = host.add(state=state, ready=False, last_error=err_info)
        backend = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=machine.id))
        with pytest.raises(WorkspaceUnavailableError, match=state):
            await backend.get_sandbox()
        await backend.aclose()


async def test_attach_missing_sandbox_raises_unavailable(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id='m_missing'))
    with pytest.raises(WorkspaceUnavailableError, match='m_missing'):
        await backend.run(['true'])
    assert not host.create_names
    await backend.aclose()


async def test_auto_resumes_once_on_machine_not_running_during_exec(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()
    machine = host.only
    # Simulate idle auto-suspend between commands.
    machine.state = 'suspended'
    machine.ready = False

    result = await backend.run(['printf', 'resumed'])
    assert (result.exit_code, result.stdout) == (0, 'resumed')
    assert machine.state == 'running' and machine.resumes == 1
    await backend.aclose()


async def test_auto_resumes_once_on_machine_not_running_during_file_ops(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    workdir = await backend.working_dir()
    machine = host.only
    target = f'{workdir}/hello.txt'

    machine.state = 'suspended'
    machine.ready = False
    await backend.write_bytes(target, b'hello')
    assert machine.resumes == 1

    machine.state = 'stopped'
    machine.ready = False
    assert await backend.read_bytes(target) == b'hello'
    assert machine.resumes == 2
    await backend.aclose()


async def test_missing_working_dir_on_attached_sandbox_raises_workspace_error(
    host: FakeInstabox, tmp_path: Path
) -> None:
    machine = host.add()
    missing = str(tmp_path.resolve() / 'does-not-exist')
    backend = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=machine.id), working_dir=missing)
    with pytest.raises(WorkspaceError, match=r'working_dir .* does not exist'):
        await backend.run(['true'])
    await backend.aclose()


async def test_missing_api_key_and_rejected_credentials_raise_unavailable(fake_instabox: FakeInstabox) -> None:
    fake_instabox.missing_api_key = True
    backend = InstaboxSandboxBackend()
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await backend.run(['true'])

    fake_instabox.missing_api_key = False
    fake_instabox.reject_credentials = True
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await backend.run(['true'])
    await backend.aclose()


async def test_create_errors_translate_accurately(host: FakeInstabox) -> None:
    host.create_errors.append(instabox.BadRequestError('bad template', code='invalid_template', status=400))
    with pytest.raises(WorkspaceUnavailableError, match='bad template'):
        await InstaboxSandboxBackend().get_sandbox()

    host.create_errors.append(instabox.OperationFailedError('no capacity', code='no_capacity'))
    with pytest.raises(WorkspaceUnavailableError, match='no capacity'):
        await InstaboxSandboxBackend().get_sandbox()

    host.create_errors.append(instabox.WaitTimeoutError('timed out waiting for create'))
    with pytest.raises(TimeoutError, match='did not create'):
        await InstaboxSandboxBackend().get_sandbox()

    # Transient server/rate-limit errors propagate unchanged for durable retries.
    host.create_errors.append(instabox.RateLimitError('slow down', code='quota_exceeded', status=429))
    with pytest.raises(instabox.RateLimitError):
        await InstaboxSandboxBackend().get_sandbox()


async def test_exec_errors_translate_accurately(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()

    # Truncated output must raise WorkspaceOutputLimitError rather than returning truncated success.
    host.truncate_output = True
    with pytest.raises(WorkspaceOutputLimitError, match='1 MiB'):
        await backend.run(['printf', 'too much'])
    host.truncate_output = False

    # Server-reported timeout returns timed_out=True -> WorkspaceTimeoutError with partial output.
    host.force_exec_result = instabox.ExecResult(
        stdout='partial-out', stderr='partial-err', exit_code=124, timed_out=True, truncated=False, signal='SIGKILL'
    )
    with pytest.raises(WorkspaceTimeoutError) as exc_info:
        await backend.run(['true'], timeout=5)
    assert (exc_info.value.stdout, exc_info.value.stderr) == ('partial-out', 'partial-err')
    host.force_exec_result = None

    # Client-side httpx timeout wrapped in APIConnectionError -> WorkspaceTimeoutError.
    timeout_err = instabox.APIConnectionError('POST /exec: read timeout')
    timeout_err.__cause__ = httpx.ReadTimeout('timed out')
    host.exec_errors.append(timeout_err)
    with pytest.raises(WorkspaceTimeoutError):
        await backend.run(['true'], timeout=2)

    # BadRequestError -> WorkspaceError.
    host.exec_errors.append(instabox.BadRequestError('bad command', code='bad_request', status=400))
    with pytest.raises(WorkspaceError, match='bad command'):
        await backend.run(['true'])

    # ConflictError (other than machine_not_running) -> WorkspaceError.
    host.exec_errors.append(instabox.ConflictError('busy', code='operation_conflict', status=409))
    with pytest.raises(WorkspaceError, match='busy'):
        await backend.run(['true'])

    # WaitTimeoutError -> WorkspaceTimeoutError.
    host.exec_errors.append(instabox.WaitTimeoutError('wait timed out'))
    with pytest.raises(WorkspaceTimeoutError):
        await backend.run(['true'])

    # Transient ServerError propagates when machine is still healthy.
    host.exec_errors.append(instabox.ServerError('backend blip', code='internal', status=500))
    with pytest.raises(instabox.ServerError):
        await backend.run(['true'])

    # PermissionDeniedError -> WorkspaceUnavailableError.
    host.exec_errors.append(instabox.PermissionDeniedError('forbidden', code='permission_denied', status=403))
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await backend.run(['true'])

    await backend.aclose()


async def test_file_errors_distinguish_guest_errors_from_control_plane_errors(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    workdir = await backend.working_dir()

    # API-key 403 during file read (machines.get also rejects credentials) -> WorkspaceUnavailableError.
    host.file_read_errors.append(instabox.PermissionDeniedError('forbidden', code='permission_denied', status=403))
    host.get_errors.append(instabox.PermissionDeniedError('forbidden', code='permission_denied', status=403))
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await backend.read_bytes(f'{workdir}/any')

    # Deleted sandbox during file read -> WorkspaceUnavailableError instead of FileNotFoundError.
    host.only.state = 'deleted'
    with pytest.raises(WorkspaceUnavailableError):
        await backend.read_bytes(f'{workdir}/any')

    await backend.aclose()


async def test_command_running_program_starting_with_dash(host: FakeInstabox, tmp_path: Path) -> None:
    script = tmp_path / '-dash-prog'
    script.write_text('#!/bin/sh\nprintf ok\n')
    script.chmod(0o755)
    backend = InstaboxSandboxBackend(working_dir=str(tmp_path.resolve()))
    result = await backend.run([str(script)])
    assert (result.exit_code, result.stdout) == (0, 'ok')
    await backend.aclose()


async def test_destroy_machine_passes_confirm_and_is_idempotent(host: FakeInstabox) -> None:
    machine = host.add()
    await destroy_machine(None, machine.id)
    assert machine.state == 'deleted'
    assert host.delete_confirms == [(machine.id, machine.id)]
    assert [c.closed for c in host.clients] == [True]

    # Deleting an already-deleted sandbox returns quietly.
    await destroy_machine(None, machine.id)

    with pytest.raises(ValueError, match='ref id cannot be empty'):
        await destroy_machine(None, '   ')

    # Rejected credentials raise WorkspaceUnavailableError.
    host.reject_credentials = True
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await destroy_machine(None, 'm_other')


async def test_supplied_client_is_not_closed_by_aclose(host: FakeInstabox) -> None:
    client = host.client()
    backend = InstaboxSandboxBackend(client=client)  # pyright: ignore[reportArgumentType]
    await backend.working_dir()
    await backend.aclose()
    assert not client.closed


async def test_aclose_waits_for_inflight_operation_and_logs_close_errors(
    host: FakeInstabox, caplog: pytest.LogCaptureFixture
) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()
    host.close_error = RuntimeError('close boom')
    await backend.aclose()
    assert 'Could not close the InstaBox API client' in caplog.text


async def test_close_deferred_while_operation_in_flight(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()
    started = anyio.Event()
    release = anyio.Event()

    async def slow_op() -> None:
        async with backend._operation():  # pyright: ignore[reportPrivateUsage]
            started.set()
            await release.wait()

    task = asyncio.create_task(slow_op())
    await started.wait()
    await backend.aclose()
    # Still open while operation is in flight.
    assert not host.clients[0].closed
    release.set()
    await task
    assert host.clients[0].closed


async def test_edge_case_error_paths_and_retries(
    host: FakeInstabox, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # 1. AuthenticationError on client construction with code != missing_api_key.
    def _bad_client(*_args: object, **_kwargs: object) -> object:
        raise instabox.AuthenticationError('expired key', code='expired', status=401)

    monkeypatch.setattr(instabox, 'Client', _bad_client)
    with pytest.raises(WorkspaceUnavailableError, match='Credential expired'):
        await InstaboxSandboxBackend().get_sandbox()
    monkeypatch.setattr(instabox, 'Client', host.client)

    # 2. Unknown snapshot during create -> NotFoundError without machine_id -> WorkspaceUnavailableError.
    host.snapshots = {'snap_valid'}
    with pytest.raises(WorkspaceUnavailableError, match='snap_bad'):
        await InstaboxSandboxBackend(snapshot_id='snap_bad').get_sandbox()
    host.snapshots = None

    # 3. Create retry after transient error reuses the same name and idempotency key.
    host.create_errors.append(instabox.ServerError('transient', code='internal', status=500))
    retry_backend = InstaboxSandboxBackend()
    with pytest.raises(instabox.ServerError):
        await retry_backend.get_sandbox()
    machine = await retry_backend.get_sandbox()
    assert host.create_names[-2] == host.create_names[-1] == machine.name
    await retry_backend.aclose()

    # 4. Attach WaitTimeoutError -> TimeoutError, transient ServerError propagates.
    stopped = host.add(state='stopped', ready=False)
    host.ensure_running_errors.append(instabox.WaitTimeoutError('still starting'))
    with pytest.raises(TimeoutError, match='did not become ready'):
        await InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=stopped.id)).get_sandbox()
    host.ensure_running_errors.append(instabox.ServerError('boom', code='internal', status=500))
    with pytest.raises(instabox.ServerError):
        await InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=stopped.id)).get_sandbox()

    # 5. _make_working_dir failure raises WorkspaceError.
    host.force_exec_result = instabox.ExecResult(
        stdout='', stderr='permission denied', exit_code=1, timed_out=False, truncated=False, signal=''
    )
    with pytest.raises(WorkspaceError, match='Could not create working_dir'):
        await InstaboxSandboxBackend(working_dir='/root/forbidden').get_sandbox()
    host.force_exec_result = None

    # 6. working_dir() failure on non-abs pwd output raises WorkspaceError.
    bad_pwd = InstaboxSandboxBackend()
    await bad_pwd.get_sandbox()
    host.force_exec_result = instabox.ExecResult(
        stdout='relative/dir\n', stderr='', exit_code=0, timed_out=False, truncated=False, signal=''
    )
    with pytest.raises(WorkspaceError, match='Could not determine the working directory'):
        await bad_pwd.working_dir()
    host.force_exec_result = None
    await bad_pwd.aclose()

    # 7. APIError with machine_error code -> WorkspaceUnavailableError; probe handles dead state and probe failure.
    errored = host.add(state='running', ready=True)
    b = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=errored.id))
    await b.working_dir()
    host.exec_errors.append(instabox.APIError('broken', code='machine_error', status=409))
    with pytest.raises(WorkspaceUnavailableError):
        await b.run(['true'])

    # Probe sees non-deleted dead state ('error') when hide_deleted=False.
    host.hide_deleted = False
    errored.state = 'error'
    host.exec_errors.append(instabox.ServerError('500', code='internal', status=500))
    with pytest.raises(WorkspaceUnavailableError):
        await b.run(['true'])

    # Probe failure is inconclusive so original ServerError propagates.
    errored.state = 'running'
    host.exec_errors.append(instabox.ServerError('500', code='internal', status=500))
    host.get_errors.append(instabox.APIConnectionError('network down'))
    with pytest.raises(instabox.ServerError):
        await b.run(['true'])
    await b.aclose()


async def test_file_error_edge_cases_and_destroy_with_client(
    host: FakeInstabox, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    backend = InstaboxSandboxBackend()
    workdir = await backend.working_dir()

    # AuthenticationError on file op -> WorkspaceUnavailableError.
    host.file_read_errors.append(instabox.AuthenticationError('bad key', code='unauthenticated', status=401))
    with pytest.raises(WorkspaceUnavailableError, match='INSTABOX_API_KEY'):
        await backend.read_bytes(f'{workdir}/x')

    # PermissionDeniedError on file op when sandbox was deleted -> WorkspaceUnavailableError.
    host.file_read_errors.append(instabox.PermissionDeniedError('denied', code='permission_denied', status=403))
    host.get_errors.append(instabox.NotFoundError('gone', code='not_found', status=404))
    with pytest.raises(WorkspaceUnavailableError):
        await backend.read_bytes(f'{workdir}/x')

    # PermissionDeniedError on file op when probe throws transient error -> falls back to PermissionError.
    host.file_read_errors.append(instabox.PermissionDeniedError('denied', code='permission_denied', status=403))
    host.get_errors.append(instabox.ServerError('blip', code='internal', status=500))
    with pytest.raises(PermissionError):
        await backend.read_bytes(f'{workdir}/x')

    # BadRequestError 'not a directory' on an actual directory -> IsADirectoryError.
    host.file_write_errors.append(
        instabox.BadRequestError('path must name a file, not a directory', code='bad_request', status=400)
    )
    with pytest.raises(IsADirectoryError):
        await backend.write_bytes(workdir, b'x')

    # BadRequestError 'not a directory' when _is_dir fails -> falls back to WorkspaceError.
    host.file_write_errors.append(
        instabox.BadRequestError('path must name a file, not a directory', code='bad_request', status=400)
    )
    host.exec_errors.append(instabox.ServerError('exec blip', code='internal', status=500))
    with pytest.raises(WorkspaceError, match='path must name a file'):
        await backend.write_bytes(f'{workdir}/notadir', b'x')

    # APIError(code='machine_error') on file op translates directly to WorkspaceUnavailableError.
    host.file_read_errors.append(instabox.APIError('sandbox errored', code='machine_error', status=409))
    with pytest.raises(WorkspaceUnavailableError):
        await backend.read_bytes(f'{workdir}/x')

    # Transient ServerError on file op when sandbox is healthy propagates; when deleted -> WorkspaceUnavailableError.
    host.file_read_errors.append(instabox.ServerError('500', code='internal', status=500))
    with pytest.raises(instabox.ServerError):
        await backend.read_bytes(f'{workdir}/x')

    host.file_read_errors.append(instabox.ServerError('500', code='internal', status=500))
    host.get_errors.append(instabox.NotFoundError('gone', code='not_found', status=404))
    with pytest.raises(WorkspaceUnavailableError):
        await backend.read_bytes(f'{workdir}/x')

    # destroy_machine with caller-owned client does not close it and propagates non-auth InstaboxError.
    client = host.client()
    host.delete_errors.append(instabox.ServerError('delete failed', code='internal', status=500))
    with pytest.raises(instabox.ServerError):
        await destroy_machine(client, host.only.id)  # pyright: ignore[reportArgumentType]
    assert not client.closed
    await destroy_machine(client, host.only.id)  # pyright: ignore[reportArgumentType]
    assert not client.closed

    # _close_quietly timeout logs warning.
    monkeypatch.setattr('pydantic_ai_harness.instabox_sandbox._backend._TEARDOWN_TIMEOUT', 0.01)
    import time

    def slow_close() -> None:
        time.sleep(0.05)

    monkeypatch.setattr(host.clients[0], 'close', slow_close)
    await backend.aclose()
    assert 'did not complete within' in caplog.text


async def test_concurrent_aclose_detaches_once(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()
    await asyncio.gather(backend.aclose(), backend.aclose())
    assert host.clients[0].closes == 1


@pytest.mark.parametrize('anyio_backend', ['trio'])
async def test_works_on_trio_backend(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    result = await backend.run(['printf', 'trio'])
    assert (result.exit_code, result.stdout) == (0, 'trio')
    await backend.aclose()
    assert [c.closed for c in host.clients] == [True]


async def test_create_readiness_timeout_still_records_ref_for_cleanup(host: FakeInstabox) -> None:
    host.wait_ready_errors.append(instabox.WaitTimeoutError('not ready yet'))
    backend = InstaboxSandboxBackend()
    with pytest.raises(TimeoutError, match='did not become ready'):
        await backend.run(['true'])
    assert backend.ref == WorkspaceRef(provider='instabox', id=host.only.id)
    assert backend.ref is not None
    # Caller can still clean up the accepted VM using the recorded ref.
    await destroy_machine(None, backend.ref.id)
    assert host.only.state == 'deleted'


async def test_create_wait_failure_propagates_or_translates_with_ref_recorded(host: FakeInstabox) -> None:
    host.operation_wait_errors.append(instabox.OperationFailedError('disk full', code='operation_failed'))
    backend = InstaboxSandboxBackend()
    with pytest.raises(WorkspaceUnavailableError, match='InstaBox failed while starting'):
        await backend.run(['true'])
    assert backend.ref is not None

    host.wait_ready_errors.append(instabox.ServerError('transient 503', code='internal', status=503))
    backend2 = InstaboxSandboxBackend()
    with pytest.raises(instabox.ServerError):
        await backend2.run(['true'])
    assert backend2.ref is not None


async def test_create_without_operation_id_waits_for_ready(host: FakeInstabox, monkeypatch: pytest.MonkeyPatch) -> None:
    orig_create = host.client().machines.create
    del orig_create
    backend = InstaboxSandboxBackend()
    # Patch _submit_create to return a machine with operation_id=None to cover the no-op-id branch.
    machine = host.add(state='creating', ready=False, operation_id=None)

    async def fake_submit(_client: object) -> instabox.Machine:
        return machine.record()

    monkeypatch.setattr(backend, '_submit_create', fake_submit)
    result = await backend.run(['printf', 'ok'])
    assert result.stdout == 'ok'
    assert backend.ref == WorkspaceRef(provider='instabox', id=machine.id)


async def test_destroy_machine_rejects_mutable_name(host: FakeInstabox) -> None:
    host.add(name='reusable-name')
    with pytest.raises(ValueError, match='canonical machine id starting with "m_"'):
        await destroy_machine(None, 'reusable-name')
    assert host.delete_confirms == []


async def test_auto_resume_bounds_ensure_running_and_respects_short_deadline(host: FakeInstabox) -> None:
    machine = host.add()
    backend = InstaboxSandboxBackend(ref=WorkspaceRef(provider='instabox', id=machine.id))
    await backend.working_dir()

    # Pause sandbox and verify a short command timeout passes a bounded resume timeout.
    machine.state = 'suspended'
    machine.ready = False
    host.ensure_running_timeouts.clear()
    res = await backend.run(['printf', 'resumed'], timeout=2.5)
    assert res.stdout == 'resumed'
    assert host.ensure_running_timeouts and host.ensure_running_timeouts[-1] <= 2.5

    # If ensure_running blocks past the command timeout, run() still raises WorkspaceTimeoutError promptly.
    machine.state = 'suspended'
    machine.ready = False
    gate = threading.Event()
    host.ensure_running_gate = gate
    try:
        with pytest.raises(WorkspaceTimeoutError):
            await backend.run(['true'], timeout=0.05)
    finally:
        gate.set()
        host.ensure_running_gate = None


async def test_read_bytes_enforces_max_size_limit(
    host: FakeInstabox, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr('pydantic_ai_harness.instabox_sandbox._backend._MAX_FILE_READ_BYTES', 16)
    backend = InstaboxSandboxBackend()
    big = tmp_path / 'big.bin'
    big.write_bytes(b'x' * 32)
    with pytest.raises(WorkspaceError, match='exceeds the 10 MiB limit'):
        await backend.read_bytes(str(big))


async def test_create_recovers_ref_when_followup_get_or_reply_fails(
    host: FakeInstabox,
) -> None:
    # Simulate server accepting POST /v1/machines, then returning 503 on the follow-up GET.
    backend = InstaboxSandboxBackend()
    backend._create_name = 'pydantic-ai-recovered-503'  # pyright: ignore[reportPrivateUsage]
    accepted = host.add(name='pydantic-ai-recovered-503', state='creating', ready=False)
    host.create_errors.append(instabox.ServerError('503 on follow-up GET', code='internal', status=503))
    res = await backend.run(['printf', 'recovered'])
    assert res.stdout == 'recovered'
    assert backend.ref == WorkspaceRef(provider='instabox', id=accepted.id)

    # Also recover on WaitTimeoutError when the machine was already created under _create_name.
    backend2 = InstaboxSandboxBackend()
    backend2._create_name = 'pydantic-ai-recovered-timeout'  # pyright: ignore[reportPrivateUsage]
    accepted2 = host.add(name='pydantic-ai-recovered-timeout', state='creating', ready=False)
    host.create_errors.append(instabox.WaitTimeoutError('lost reply'))
    res2 = await backend2.run(['printf', 'recovered2'])
    assert res2.stdout == 'recovered2'
    assert backend2.ref == WorkspaceRef(provider='instabox', id=accepted2.id)


async def test_destroy_machine_retries_operation_conflict(host: FakeInstabox, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr('pydantic_ai_harness.instabox_sandbox._backend.anyio.sleep', _no_sleep)
    machine = host.add()
    host.delete_errors.append(instabox.ConflictError('create still active', code='operation_conflict', status=409))
    await destroy_machine(None, machine.id)
    assert machine.state == 'deleted'

    # Non-operation_conflict ConflictError is not retried.
    machine2 = host.add()
    host.delete_errors.append(instabox.ConflictError('bad confirm', code='delete_confirmation_required', status=409))
    with pytest.raises(instabox.ConflictError):
        await destroy_machine(None, machine2.id)


async def test_deferred_aclose_resets_flag_so_reused_backend_retains_client(host: FakeInstabox) -> None:
    backend = InstaboxSandboxBackend()
    await backend.working_dir()
    first_client = host.clients[0]

    # Defer aclose() while an operation is active; the first client closes once that op ends.
    async with backend._operation():  # pyright: ignore[reportPrivateUsage]
        await backend.aclose()
        assert not first_client.closed
    assert first_client.closed

    # Reusing the backend opens a second client and keeps it open across multiple operations.
    await backend.run(['true'])
    second_client = host.clients[1]
    assert not second_client.closed
    await backend.run(['true'])
    assert len(host.clients) == 2
    assert not second_client.closed
    await backend.aclose()
    assert second_client.closed


async def test_malformed_api_key_rejected_without_leaking_secret(
    host: FakeInstabox, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = 'ibk_super_secret_value\n'
    monkeypatch.setenv('INSTABOX_API_KEY', secret)
    backend = InstaboxSandboxBackend()
    with pytest.raises(WorkspaceUnavailableError, match='API key is malformed') as exc_info:
        await backend.working_dir()
    assert 'ibk_super_secret_value' not in str(exc_info.value)
    assert exc_info.value.__cause__ is None

    # Valid env key passes validation cleanly.
    monkeypatch.setenv('INSTABOX_API_KEY', 'ibk_valid_key')
    valid_backend = InstaboxSandboxBackend()
    await valid_backend.working_dir()
    await valid_backend.aclose()

    # Caller-supplied client carrying a malformed key is rejected before sending requests.
    bad_client = instabox.Client(api_key=secret)
    try:
        with pytest.raises(WorkspaceUnavailableError, match='API key is malformed') as client_exc:
            await InstaboxSandboxBackend(client=bad_client).working_dir()
        assert 'ibk_super_secret_value' not in str(client_exc.value)
        assert client_exc.value.__cause__ is None

        with pytest.raises(WorkspaceUnavailableError, match='API key is malformed') as destroy_exc:
            await destroy_machine(bad_client, 'm_1')
        assert 'ibk_super_secret_value' not in str(destroy_exc.value)
        assert destroy_exc.value.__cause__ is None
    finally:
        bad_client.close()
