"""`AzureContainerAppsSandboxBackend` tests beyond `WorkspaceBackendSuite`."""

from __future__ import annotations

import json
import os
import shutil
import types
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import NoReturn

import anyio
import pytest
from azure.containerapps.sandbox.aio import SandboxClient, SandboxGroupClient
from azure.containerapps.sandbox.models import ExecResult
from azure.core.credentials import AccessToken
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError, ServiceRequestError, ServiceResponseError
from azure.core.pipeline.transport import AsyncHttpTransport
from azure.core.rest import AsyncHttpResponse, HttpRequest

# `WorkspaceCall` and `execute_call` are core's internal durable-workspace activity entry points (no public re-export).
from pydantic_ai.durable_exec._workspace import WorkspaceCall, execute_call
from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    Workspace,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from ..._timeouts import READINESS_WAIT_TIMEOUT
from .fake_azure import FakeAzure, FakeCredential, FakeGroupClient, authentication_error, http_error

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='the fake runs commands on a POSIX host')

_LIFECYCLE = 'pydantic_ai_harness.azure_container_apps_sandbox._lifecycle'
_COMMANDS = 'pydantic_ai_harness.azure_container_apps_sandbox._commands'


def _ref(sandbox_id: str) -> WorkspaceRef:
    return WorkspaceRef(provider='azure-container-apps', id=sandbox_id)


async def _assert_process_terminated(pid: int) -> None:
    """Assert `pid` has exited, tolerating brief exit or zombie state before PID 1 reaps it."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: waiting for kernel to process SIGKILL before PID 1 reaps the detached child
        while True:  # pragma: no branch
            result = await anyio.run_process(['ps', '-o', 'stat=', '-p', str(pid)], check=False)
            stat = result.stdout.decode(errors='replace').strip()
            if result.returncode != 0 or not stat or stat.startswith('Z'):
                return
            # Process may still be transitioning to zombie/reaped right after SIGKILL on a loaded runner.
            await anyio.sleep(0.02)  # pragma: lax no cover


# Minimal in-memory transport double for testing the real `SandboxGroupClient` pipeline.
class _StubCredential:  # pragma: lax no cover
    async def get_token(self, *scopes: str, **kwargs: object) -> AccessToken:
        return AccessToken('test-token', 9_999_999_999)

    async def close(self) -> None:
        pass


# Minimal HTTP response double; only the methods Azure's pipeline calls are exercised.
class _StubResponse(AsyncHttpResponse):  # pragma: lax no cover
    def __init__(self, request: HttpRequest, status: int, body: bytes = b'{}') -> None:
        self._request = request
        self._status = status
        self._body = body
        self._headers = {'content-type': 'application/json'}
        self._encoding: str | None = 'utf-8'

    @property
    def request(self) -> HttpRequest:
        return self._request

    @property
    def status_code(self) -> int:
        return self._status

    @property
    def headers(self) -> dict[str, str]:
        return self._headers

    @property
    def reason(self) -> str:
        return ''

    @property
    def content_type(self) -> str:
        return 'application/json'

    @property
    def is_closed(self) -> bool:
        return True

    @property
    def is_stream_consumed(self) -> bool:
        return True

    @property
    def encoding(self) -> str | None:
        return self._encoding

    @encoding.setter
    def encoding(self, value: str | None) -> None:
        self._encoding = value

    @property
    def url(self) -> str:
        return self._request.url

    @property
    def content(self) -> bytes:
        return self._body

    def text(self, encoding: str | None = None) -> str:
        return self._body.decode(encoding or 'utf-8', errors='replace')

    def json(self) -> object:
        return json.loads(self._body.decode('utf-8'))

    def raise_for_status(self) -> None:
        pass

    async def read(self) -> bytes:
        return self._body

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> _StubResponse:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass

    async def iter_bytes(self, **kwargs: object) -> AsyncIterator[bytes]:
        yield self._body

    async def iter_raw(self, **kwargs: object) -> AsyncIterator[bytes]:
        yield self._body


# Minimal async transport double for `SandboxGroupClient`.
class _StubTransport(AsyncHttpTransport[HttpRequest, AsyncHttpResponse]):  # pragma: lax no cover
    def __init__(self, handler: Callable[[HttpRequest], tuple[int, bytes]]) -> None:
        self._handler = handler
        self.requests: list[HttpRequest] = []

    async def send(self, request: HttpRequest, **kwargs: object) -> AsyncHttpResponse:
        self.requests.append(request)
        status, body = self._handler(request)
        return _StubResponse(request, status, body)

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> _StubTransport:
        return self

    async def __aexit__(self, *args: object) -> None:
        pass


def _real_group(handler: Callable[[HttpRequest], tuple[int, bytes]]) -> tuple[SandboxGroupClient, _StubTransport]:
    transport = _StubTransport(handler)
    client = SandboxGroupClient(
        'https://management.westeurope.azuredevcompute.io',
        _StubCredential(),  # pyright: ignore[reportArgumentType]
        subscription_id='sub',
        resource_group='rg',
        sandbox_group='sg',
        transport=transport,
    )
    return client, transport


class TestCreate:
    async def test_configured_options_and_image_sources(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(
            cpu='2000m', memory='4096Mi', idle_timeout=900, auto_suspend_mode='Disk'
        )
        await backend.working_dir()
        assert backend.ref is not None
        state = fake_azure.sandboxes[backend.ref.id]
        kwargs = state.create_kwargs
        assert kwargs['disk'] == 'ubuntu'
        assert (kwargs['cpu'], kwargs['memory']) == ('2000m', '4096Mi')
        assert (kwargs['auto_suspend_seconds'], kwargs['auto_suspend_mode']) == (900, 'Disk')
        assert kwargs['retry_total'] == 0
        assert state.labels['pydantic-ai-create'].startswith('pydantic-ai-')
        await backend.aclose()

        for expected in (
            {'disk': 'python', 'disk_id': None, 'snapshot_id': None},
            {'disk': None, 'disk_id': 'image-1', 'snapshot_id': None},
            {'disk': None, 'disk_id': None, 'snapshot_id': 'snap-1'},
        ):
            b = AzureContainerAppsSandboxBackend(
                disk=expected['disk'], disk_id=expected['disk_id'], snapshot_id=expected['snapshot_id']
            )
            sbx = await b.get_sandbox()
            ck = fake_azure.sandboxes[sbx.sandbox_id].create_kwargs
            assert {k: ck[k] for k in expected} == expected
            if expected['snapshot_id'] is not None:
                assert 'labels' not in ck and 'cpu' not in ck
            await b.aclose()

    @pytest.mark.parametrize(
        ('build', 'match'),
        [
            (lambda: AzureContainerAppsSandboxBackend(disk='ubuntu', snapshot_id='snap-1'), 'at most one of'),
            (lambda: AzureContainerAppsSandboxBackend(disk_id=''), 'disk_id'),
            (
                lambda: AzureContainerAppsSandboxBackend(snapshot_id='snap-1', cpu='2000m'),
                'Cannot combine `snapshot_id`',
            ),
            (
                lambda: AzureContainerAppsSandboxBackend(snapshot_id='snap-1', auto_suspend_mode='Disk'),
                'Cannot combine `snapshot_id`',
            ),
            (lambda: AzureContainerAppsSandboxBackend(idle_timeout=0), 'idle_timeout'),
            (lambda: AzureContainerAppsSandboxBackend(idle_timeout=True), 'idle_timeout'),
            (
                lambda: AzureContainerAppsSandboxBackend(auto_suspend_mode='Hibernate'),  # pyright: ignore[reportArgumentType]
                'auto_suspend_mode',
            ),
        ],
    )
    def test_invalid_create_options_are_refused(self, build: Callable[[], object], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            build()

    async def test_creating_sandbox_waits_for_running(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_LIFECYCLE}._STATE_POLL_INTERVAL', 0.01)
        fake_azure.initial_states = ['Creating', 'Starting']
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        assert not fake_azure.sandboxes[sandbox.sandbox_id].pending_states
        assert backend.ref == _ref(sandbox.sandbox_id)
        await backend.aclose()

    async def test_create_errors_map_correctly(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('create_sandbox', http_error(400, 'disk image "nope" not found'))
        with pytest.raises(WorkspaceUnavailableError, match='disk image "nope" not found'):
            await AzureContainerAppsSandboxBackend(disk='nope').get_sandbox()

        fake_azure.fail('create_sandbox', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend().get_sandbox()

        for status in (429, 503):
            err = http_error(status, 'try again')
            fake_azure.fail('create_sandbox', err)
            backend = AzureContainerAppsSandboxBackend()
            with pytest.raises(type(err)) as raised:
                await backend.get_sandbox()
            assert raised.value is err
            # Retry on same backend reuses the owned client and succeeds.
            assert (await backend.get_sandbox()).sandbox_id in fake_azure.sandboxes
            await backend.aclose()

    async def test_working_dir_created_and_canonical_for_commands(self, fake_azure: FakeAzure) -> None:
        real_dir = fake_azure.root / 'real_work'
        real_dir.mkdir()
        link_dir = fake_azure.root / 'work_link'
        link_dir.symlink_to(real_dir)

        backend = AzureContainerAppsSandboxBackend(working_dir=str(link_dir))
        assert await backend.working_dir() == str(real_dir)

        # Even if the symlink is later repointed, commands still run in the canonical directory.
        other_dir = fake_azure.root / 'other_work'
        other_dir.mkdir()
        link_dir.unlink()
        link_dir.symlink_to(other_dir)
        assert (await backend.run(['pwd'])).stdout.strip() == str(real_dir)
        await backend.aclose()

        # 409 during pending working_dir creation resumes once; persistent 409 and invalid path raise WorkspaceError.
        dir2 = fake_azure.root / 'work2'
        b2 = AzureContainerAppsSandboxBackend(working_dir=str(dir2))
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'))
        assert await b2.working_dir() == str(dir2)
        await b2.aclose()

        b3 = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root / 'work3'))
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await b3.get_sandbox()
        await b3.aclose()

        blocker = fake_azure.root / 'blocker'
        blocker.write_bytes(b'')
        bad = AzureContainerAppsSandboxBackend(working_dir=str(blocker / 'work'))
        with pytest.raises(WorkspaceError, match='Could not create `working_dir`'):
            await bad.run(['true'])
        # Removing the blocker allows the next operation on the same backend to finish pending working_dir setup.
        blocker.unlink()
        assert await bad.working_dir() == str(blocker / 'work')
        await bad.aclose()

    async def test_ambiguous_create_and_durable_token_reconciliation(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        other_id = fake_azure.add()
        group = fake_azure.group()
        real_create = group.create_sandbox

        async def create_then_timeout(*, labels: dict[str, str] | None = None, **kwargs: object) -> NoReturn:
            await real_create(labels=labels, **kwargs)
            raise TimeoutError('lost reply')

        # 1. Durable replay through core `execute_call(..., create_token=...)` on two fresh backends.
        group.create_sandbox = create_then_timeout
        first = AzureContainerAppsSandboxBackend(client=group)
        with pytest.raises(TimeoutError):
            await execute_call(Workspace(first), WorkspaceCall(method='ensure'), create_token='durable-tok-1')
        assert len(fake_azure.sandboxes) == 2 and first.ref is None

        group.create_sandbox = real_create
        reconstructed = AzureContainerAppsSandboxBackend(client=group)
        await execute_call(Workspace(reconstructed), WorkspaceCall(method='ensure'), create_token='durable-tok-1')
        assert len(fake_azure.sandboxes) == 2 and reconstructed.ref is not None
        assert reconstructed.ref.id != other_id

        # Deleting sandbox under the same label is skipped and replaced cleanly.
        fake_azure.sandboxes[reconstructed.ref.id].state = 'Deleting'
        third = AzureContainerAppsSandboxBackend(client=group)
        await execute_call(Workspace(third), WorkspaceCall(method='ensure'), create_token='durable-tok-1')
        assert third.ref is not None and third.ref.id != reconstructed.ref.id and len(fake_azure.sandboxes) == 3

        # 2. Local `_CREATE_TIMEOUT` firing via `anyio.fail_after` still reconciles by label on retry (no duplicate).
        monkeypatch.setattr(f'{_LIFECYCLE}._CREATE_TIMEOUT', 0.05)
        b_stalled = AzureContainerAppsSandboxBackend(client=group)
        before_count = len(fake_azure.sandboxes)

        async def create_then_stall(*, labels: dict[str, str] | None = None, **kwargs: object) -> NoReturn:
            await real_create(labels=labels, **kwargs)
            await anyio.sleep_forever()
            assert False

        group.create_sandbox = create_then_stall
        with pytest.raises(TimeoutError):
            await b_stalled.get_sandbox()
        assert len(fake_azure.sandboxes) == before_count + 1 and b_stalled.ref is None

        group.create_sandbox = real_create
        await b_stalled.get_sandbox()
        assert len(fake_azure.sandboxes) == before_count + 1 and b_stalled.ref is not None

        # 3. Failed reconciliation propagates instead of issuing a duplicate create POST.
        b2 = AzureContainerAppsSandboxBackend()
        fake_azure.fail('create_sandbox', TimeoutError('timed out'))
        with pytest.raises(TimeoutError):
            await b2.get_sandbox()
        fake_azure.fail('list_sandboxes', RuntimeError('list failed'))
        with pytest.raises(RuntimeError, match='list failed'):
            await b2.get_sandbox()
        fake_azure.fail('list_sandboxes', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await b2.get_sandbox()
        await b2.get_sandbox()
        assert b2.ref is not None
        await b2.aclose()


class TestAttachAndLifecycle:
    def test_bad_refs_are_refused(self) -> None:
        with pytest.raises(ValueError):
            AzureContainerAppsSandboxBackend(ref=WorkspaceRef(provider='e2b', id='x'))
        with pytest.raises(ValueError, match='cannot be empty'):
            AzureContainerAppsSandboxBackend(ref=_ref(' '))

    @pytest.mark.parametrize('state', [None, 'Failed', 'Deleting', 'UnknownState'])
    async def test_unusable_sandbox_is_unavailable(self, fake_azure: FakeAzure, state: str | None) -> None:
        sandbox_id = 'sbx-gone' if state is None else fake_azure.add(state)
        with pytest.raises(WorkspaceUnavailableError, match=sandbox_id):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

    async def test_stopping_and_transitional_races_wait_then_resume(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_LIFECYCLE}._STATE_POLL_INTERVAL', 0.01)
        sandbox_id = fake_azure.add('Suspended', pending_states=['Stopping'])
        fake_azure.fail('ensure_running', RuntimeError("Sandbox is in unexpected state 'Starting'."))
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id))
        await backend.get_sandbox()
        assert fake_azure.sandboxes[sandbox_id].resumes == 1
        await backend.aclose()

    async def test_lifecycle_timeout_and_ensure_running_errors(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_LIFECYCLE}._LIFECYCLE_TIMEOUT', 0.05)
        monkeypatch.setattr(f'{_LIFECYCLE}._STATE_POLL_INTERVAL', 0.01)
        with pytest.raises(TimeoutError):
            await AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add('Creating'))).get_sandbox()

        sandbox_id = fake_azure.add('Suspended')
        for err, match in (
            (authentication_error(), 'Data Owner'),
            (ResourceNotFoundError(message='gone'), sandbox_id),
            (RuntimeError('administratively disabled'), 'administratively disabled'),
        ):
            fake_azure.fail('ensure_running', err)
            with pytest.raises(WorkspaceUnavailableError, match=match):
                await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

        # Non-403/404 4xx on ensure_running maps to WorkspaceError; 503 propagates.
        fake_azure.fail('ensure_running', http_error(400, 'bad state query'))
        with pytest.raises(WorkspaceError, match='bad state query'):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()
        err503 = http_error(503, 'retry later')
        fake_azure.fail('ensure_running', err503)
        with pytest.raises(HttpResponseError) as r503:
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()
        assert r503.value is err503

        # Non-403/404 4xx on destroy maps to WorkspaceError; 503 propagates.
        fake_azure.fail('delete_sandbox', http_error(400, 'bad delete'))
        with pytest.raises(WorkspaceError, match='Could not delete'):
            await AzureContainerAppsSandbox[None]().destroy(_ref(sandbox_id))
        fake_azure.fail('delete_sandbox', err503)
        with pytest.raises(HttpResponseError) as d503:
            await AzureContainerAppsSandbox[None]().destroy(_ref(sandbox_id))
        assert d503.value is err503

    async def test_proactive_idle_resume_vs_409_recovery_and_problem_details(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = [1000.0]
        monkeypatch.setattr(f'{_LIFECYCLE}.time', types.SimpleNamespace(monotonic=lambda: now[0]))
        sandbox_id = fake_azure.add('Suspended')
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id), idle_timeout=60)
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 1

        # Stopped externally inside idle window: 409 triggers recovery.
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        now[0] += 10
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 2
        assert fake_azure.not_running_rejections == 1

        # Past idle window: proactive resume avoids a 409 rejection.
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        now[0] += 61
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 3
        assert fake_azure.not_running_rejections == 1

        # ProblemDetails 409 JSON `detail` also triggers recovery; non-JSON / non-dict 409 surfaces cleanly.
        req = HttpRequest('POST', 'https://management.westeurope.azuredevcompute.io/exec')
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        fake_azure.fail(
            'exec',
            HttpResponseError(
                message='Conflict', response=_StubResponse(req, 409, b'{"detail": "sandbox is stopped", "title": 123}')
            ),
        )
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 4

        for payload in (b'not json', b'[]'):
            fake_azure.fail('exec', HttpResponseError(message='Conflict', response=_StubResponse(req, 409, payload)))
            with pytest.raises(WorkspaceError):
                await backend.exists('/')

        # A 409 whose text merely names a file called "stopped" is NOT mistaken for sandbox state.
        fake_azure.fail('exec', http_error(409, 'conflict on /tmp/stopped: file exists'))
        with pytest.raises(WorkspaceError, match='/tmp/stopped'):
            await backend.exists('/')

        # Persistent 409 raises WorkspaceError (no infinite retry).
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await backend.exists('/')
        await backend.aclose()

    async def test_missing_working_dir_on_attached_sandbox(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add()), working_dir='/nonexistent/pydantic-ai')
        assert await backend.exists('/')
        with pytest.raises(WorkspaceError, match='Could not determine the working directory'):
            await backend.run(['true'])
        await backend.aclose()


class TestRealSdkPipeline:
    async def test_create_503_and_destroy_403_do_not_retry(self) -> None:
        group, transport = _real_group(lambda req: (503, b'{"message":"overloaded"}'))
        async with group:
            with pytest.raises(HttpResponseError):
                await AzureContainerAppsSandboxBackend(client=group).get_sandbox()
        assert len(transport.requests) == 1

        group2, transport2 = _real_group(lambda req: (403, b'{"message":"forbidden"}'))
        async with group2:
            with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
                await AzureContainerAppsSandbox[None](client=group2).destroy(_ref('sbx-1'))
        assert len(transport2.requests) == 1

    async def test_creating_then_running_and_streamed_write_on_real_sdk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(f'{_LIFECYCLE}._STATE_POLL_INTERVAL', 0.01)
        states = iter(['Creating', 'Running'])
        uploaded: list[bytes] = []

        def handler(req: HttpRequest) -> tuple[int, bytes]:
            if req.method == 'POST' and req.url.endswith('/sandboxes?api-version=2026-09-01-preview'):
                return 201, json.dumps({'id': 'sbx-real', 'state': 'Creating'}).encode()
            if req.method == 'GET' and '/sandboxes/sbx-real?' in req.url:
                return 200, json.dumps({'id': 'sbx-real', 'state': next(states, 'Running')}).encode()
            if '/files' in req.url:
                body = req.data
                uploaded.append(body.read() if hasattr(body, 'read') else bytes(body or b''))
                return 201, b'{}'
            assert False, f'Unexpected request: {req.method} {req.url}'

        group, _ = _real_group(handler)
        async with group:
            backend = AzureContainerAppsSandboxBackend(client=group)
            await backend.write_bytes('/tmp/hello.txt', b'hello-stream')
            assert backend.ref == _ref('sbx-real')
            assert uploaded == [b'hello-stream']

    async def test_first_write_create_400_sends_one_post_and_problem_details_symlink_retries(self) -> None:
        # 1. Provisioning failure during first write_bytes must NOT trigger a second create POST.
        group, transport = _real_group(lambda req: (400, b'{"message":"invalid disk"}'))
        async with group:
            with pytest.raises(WorkspaceUnavailableError, match='invalid disk'):
                await AzureContainerAppsSandboxBackend(client=group).write_bytes('/tmp/a', b'x')
        assert len(transport.requests) == 1

        # 2. ProblemDetails 400 whose `detail` names symlink refusal triggers the symlink resolution retry.
        writes: list[str] = []

        def symlink_handler(req: HttpRequest) -> tuple[int, bytes]:
            if req.method == 'POST' and req.url.endswith('/sandboxes?api-version=2026-09-01-preview'):
                return 201, json.dumps({'id': 'sbx-sym', 'state': 'Running'}).encode()
            if req.method == 'GET' and '/sandboxes/sbx-sym?' in req.url:
                return 200, json.dumps({'id': 'sbx-sym', 'state': 'Running'}).encode()
            if '/exec' in req.url:
                cmd = json.loads(req.content).get('command', '')
                # `_ShellFilesystem.realpath` expects `<len>\n<base64>`; `_resolve_symlink_target` expects `<base64>`.
                encoded = 'L3RtcC9yZWFs'  # base64('/tmp/real')
                stdout = f'9\n{encoded}\n' if 'rest=' in cmd else encoded
                return 200, json.dumps({'exitCode': 0, 'stdout': stdout, 'stderr': ''}).encode()
            if '/files' in req.url:
                writes.append(req.url)
                if len(writes) == 1:
                    return 400, json.dumps(
                        {'title': 'Bad Request', 'detail': 'too many levels of symbolic links'}
                    ).encode()
                return 201, b'{}'
            assert False, f'Unexpected request: {req.method} {req.url}'

        group2, _ = _real_group(symlink_handler)
        async with group2:
            backend = AzureContainerAppsSandboxBackend(client=group2)
            await backend.write_bytes('/tmp/link', b'payload')
        assert len(writes) == 2


class TestClient:
    async def test_env_config_endpoint_override_and_reopen(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        [group] = fake_azure.groups
        assert (group.endpoint, group.settings) == (
            'https://management.westeurope.azuredevcompute.io',
            {'subscription_id': 'subscription', 'resource_group': 'group', 'sandbox_group': 'sandboxes'},
        )
        await backend.aclose()
        assert group.close_calls == 1 and fake_azure.credentials[0].close_calls == 1

        ref = backend.ref
        await backend.get_sandbox()
        assert len(fake_azure.groups) == 2 and backend.ref == ref
        await backend.aclose()

        monkeypatch.setenv('AZURE_CONTAINERAPPS_SANDBOX_ENDPOINT', 'https://sandboxes.example')
        monkeypatch.delenv('AZURE_CONTAINERAPPS_SANDBOX_REGION')
        b2 = AzureContainerAppsSandboxBackend()
        await b2.get_sandbox()
        assert fake_azure.groups[-1].endpoint == 'https://sandboxes.example'
        await b2.aclose()

    async def test_missing_env_failed_build_and_passed_client(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv('AZURE_CONTAINERAPPS_SANDBOX_GROUP')
        with pytest.raises(WorkspaceUnavailableError, match='AZURE_CONTAINERAPPS_SANDBOX_GROUP'):
            await AzureContainerAppsSandboxBackend().get_sandbox()

        monkeypatch.setenv('AZURE_CONTAINERAPPS_SANDBOX_GROUP', 'sandboxes')
        fake_azure.fail('SandboxGroupClient', ValueError('bad endpoint'))
        with pytest.raises(ValueError, match='bad endpoint'):
            await AzureContainerAppsSandboxBackend().get_sandbox()
        assert [c.close_calls for c in fake_azure.credentials] == [1]

        group = fake_azure.group()
        backend = AzureContainerAppsSandboxBackend(client=group)
        await backend.get_sandbox()
        await backend.aclose()
        assert group.close_calls == 0

    async def test_first_use_aclose_and_concurrent_teardown(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Overlapping `aclose()` during first-use open still closes the client once the operation finishes.
        opened = anyio.Event()
        release = anyio.Event()
        backend = AzureContainerAppsSandboxBackend()
        real_open = fake_azure.credential_factory

        def gated_cred() -> FakeCredential:
            opened.set()
            return real_open()

        monkeypatch.setattr(f'{_LIFECYCLE}.DefaultAzureCredential', gated_cred)
        orig_create_sandbox = fake_azure.group_factory

        def slow_group(endpoint: str, credential: object, **kwargs: object) -> FakeGroupClient:
            g = orig_create_sandbox(endpoint, credential, **kwargs)
            orig = g.create_sandbox

            async def delayed(*, labels: dict[str, str] | None = None, **kw: object) -> SandboxClient:
                await release.wait()
                return await orig(labels=labels, **kw)

            g.create_sandbox = delayed
            return g

        monkeypatch.setattr(f'{_LIFECYCLE}.SandboxGroupClient', slow_group)

        async def acquire_task() -> None:
            await backend.get_sandbox()

        async with anyio.create_task_group() as tasks:
            tasks.start_soon(acquire_task)
            await opened.wait()
            await backend.aclose()
            release.set()
        assert fake_azure.groups[0].close_calls == 1 and fake_azure.credentials[0].close_calls == 1
        # One-shot deferred close does not affect subsequent standalone use.
        await backend.get_sandbox()
        assert not fake_azure.groups[-1].closed
        await backend.aclose()
        assert fake_azure.groups[-1].close_calls == 1
        # Calling aclose() again when already closed is a quiet no-op.
        await backend.aclose()

    async def test_failing_and_stalled_closes_still_close_credential(
        self, fake_azure: FakeAzure, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('close', RuntimeError('connection reset'))
        await backend.aclose()
        assert 'connection reset' in caplog.text and fake_azure.credentials[0].close_calls == 1

        b2 = AzureContainerAppsSandboxBackend()
        await b2.get_sandbox()
        monkeypatch.setattr(f'{_LIFECYCLE}.TEARDOWN_TIMEOUT', 0.05)
        monkeypatch.setattr(fake_azure.groups[-1], 'close', anyio.sleep_forever)
        await b2.aclose()
        assert 'did not complete within 0.05s' in caplog.text
        assert fake_azure.credentials[-1].close_calls == 1

    async def test_trio_is_refused(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()

        async def operate() -> None:
            await backend.get_sandbox()

        with pytest.raises(UserError, match='asyncio'):
            await anyio.to_thread.run_sync(lambda: anyio.run(operate, backend='trio'))


class TestCommands:
    async def test_env_layering_non_identifier_keys_and_not_in_supervisor_argv(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(
            env={'A': 'backend', 'B': 'backend', 'sample-key': 'SUPER_SECRET', 'FOO\n': 'newline-key'}
        )
        res = await backend.run('printf %s-%s "$A" "$B"', shell=True, env={'B': 'command'})
        assert res.stdout == 'backend-command'

        env_bin = shutil.which('env')
        assert env_bin is not None
        direct = await backend.run([env_bin], env={'PWD': '/custom/pwd', 'PATH': '/nonexistent'})
        assert 'sample-key=SUPER_SECRET\n' in direct.stdout
        assert 'FOO\n=newline-key\n' in direct.stdout
        assert 'PWD=/custom/pwd\n' in direct.stdout

        # Verify secret value is not exposed in supervisor argv (`ps -o args=`).
        ps_out = await backend.run('ps -o args= -p $PPID', shell=True)
        assert 'SUPER_SECRET' not in ps_out.stdout

        # Umask inside the command matches the host/sandbox umask rather than the launcher's 077.
        expected_umask = os.umask(0o022)
        os.umask(expected_umask)
        umask_res = await backend.run('umask', shell=True)
        assert int(umask_res.stdout.strip(), 8) == expected_umask
        await backend.aclose()

    async def test_removed_working_dir_after_cache_raises_workspace_error(self, fake_azure: FakeAzure) -> None:
        work = fake_azure.root / 'ephemeral_work'
        work.mkdir()
        backend = AzureContainerAppsSandboxBackend(working_dir=str(work))
        assert await backend.working_dir() == str(work)
        work.rmdir()
        with pytest.raises(WorkspaceError, match='Could not start the command'):
            await backend.run(['true'])
        await backend.aclose()

    async def test_supervisor_death_and_late_launch_fencing(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        # Killing the supervisor shell (or Disk-mode suspend losing the process) fails promptly and kills surviving children.
        survivor_pid = fake_azure.root / 'survivor.pid'
        with (
            anyio.fail_after(READINESS_WAIT_TIMEOUT),
            pytest.raises(WorkspaceError, match='without recording an exit status'),
        ):
            await backend.run(f'echo $$ > {survivor_pid}; kill -9 $PPID; exec sleep 30', shell=True)
        await _assert_process_terminated(int(survivor_pid.read_text().strip()))

        # If a launch times out before completing, stop keeps `$D/stop` so a late launch is fenced and never runs.
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec
        captured_launch: list[str] = []

        async def slow_launch(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if not captured_launch:
                captured_launch.append(command)
                await anyio.sleep_forever()
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', slow_launch)
        marker = fake_azure.root / 'late_launch_ran'
        with pytest.raises(WorkspaceTimeoutError):
            # real-wait: triggers timeout while fake launch exec is stalled
            await backend.run(f'touch {marker}', shell=True, timeout=0.1)
        # Replaying the captured late launch after stop fails and never creates the marker.
        late = await real_exec(captured_launch[0])
        assert late.exit_code != 0 and not marker.exists()
        await backend.aclose()

    async def test_sigint_keeps_default_disposition_in_command(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        res = await backend.run('kill -INT $$; echo survived', shell=True)
        assert res.exit_code != 0 and 'survived' not in res.stdout
        await backend.aclose()

    async def test_nul_and_missing_setsid_are_refused(self, fake_azure: FakeAzure, tmp_path: Path) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(ValueError, match='NUL'):
            await backend.run('echo hi\x00', shell=True)
        assert fake_azure.sandboxes == {}

        tools = tmp_path / 'bin'
        tools.mkdir()
        await backend.working_dir()
        fake_azure.path = str(tools)
        with pytest.raises(WorkspaceError, match='no `setsid`'):
            await backend.run('touch started', shell=True)
        assert not (fake_azure.root / 'started').exists()
        await backend.aclose()

    async def test_timeout_partial_output_and_descendant_sigkill(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec
        active_scope: list[anyio.CancelScope] = []
        real_move_on_after = anyio.move_on_after

        def capture_scope(delay: float | None, *, shield: bool = False) -> anyio.CancelScope:
            scope = real_move_on_after(delay, shield=shield)
            if not shield:
                active_scope.append(scope)
            return scope

        monkeypatch.setattr(anyio, 'move_on_after', capture_scope)

        # Cancel the deadline as soon as the detached command writes its marker, avoiding real-clock startup races.
        async def run_until_ready(command: str, ready_file: Path) -> WorkspaceTimeoutError:
            marker = anyio.Path(ready_file)

            async def exec_until_ready(
                cmd: str, *, working_directory: str | None = None, **kwargs: object
            ) -> ExecResult:
                res = await real_exec(cmd, working_directory=working_directory, **kwargs)
                if 'head -c 32 "$D/rc"' in cmd and await marker.exists() and (await marker.stat()).st_size > 0:
                    active_scope[-1].cancel()
                return res

            monkeypatch.setattr(sandbox, 'exec', exec_until_ready)
            with pytest.raises(WorkspaceTimeoutError) as raised:
                await backend.run(command, shell=True, timeout=READINESS_WAIT_TIMEOUT)
            return raised.value

        ready = fake_azure.root / 'ready'
        raised = await run_until_ready(f'printf started; printf oops >&2; echo ok > {ready}; sleep 30', ready)
        assert (raised.stdout, raised.stderr) == ('started', 'oops')

        # A descendant ignoring SIGTERM is killed by SIGKILL escalation when the command times out.
        pid_file = fake_azure.root / 'descendant.pid'
        await run_until_ready(
            f'sh -c \'trap "" TERM; echo $$ > {pid_file}; exec sleep 30\' & exec sleep 30',
            pid_file,
        )
        await _assert_process_terminated(int(pid_file.read_text().strip()))

        # Undecodable base64 tail reads as empty rather than crashing.
        async def corrupt_stop(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            res = await real_exec(command, working_directory=working_directory, **kwargs)
            if ': > "$D/stop"' in command:
                return ExecResult(exit_code=0, stdout='aGk=\nnot base64!\n', stderr='', execution_time_ms=0)
            if 'head -c 32 "$D/rc"' in command:
                active_scope[-1].cancel()
            return res

        monkeypatch.setattr(sandbox, 'exec', corrupt_stop)
        with pytest.raises(WorkspaceTimeoutError) as raised2:
            await backend.run('sleep 30', shell=True, timeout=READINESS_WAIT_TIMEOUT)
        assert (raised2.value.stdout, raised2.value.stderr) == ('hi', '')
        await backend.aclose()

    async def test_output_limit_enforced_both_live_and_after_exit(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._MAX_OUTPUT_BYTES', 100)
        monkeypatch.setattr(f'{_COMMANDS}._OUTPUT_PREVIEW_BYTES', 10)
        backend = AzureContainerAppsSandboxBackend()

        # Exited command exceeding limit (post-exit `done 0 200 0` path deterministic regardless of poll timing).
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        async def report_over_limit_done(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            res = await real_exec(command, working_directory=working_directory, **kwargs)
            if 'head -c 32 "$D/rc"' in command and res.stdout.strip().startswith('done '):
                return ExecResult(exit_code=0, stdout='done 0 200 0\n', stderr='', execution_time_ms=0)
            return res

        monkeypatch.setattr(sandbox, 'exec', report_over_limit_done)
        with pytest.raises(WorkspaceOutputLimitError) as raised:
            await backend.run('head -c 10 /dev/zero | tr "\\0" x', shell=True)
        assert (raised.value.limit, raised.value.stdout, raised.value.stderr) == (100, 'x' * 10, '')

        # Still-running command exceeding limit is stopped mid-run.
        monkeypatch.setattr(sandbox, 'exec', real_exec)
        with pytest.raises(WorkspaceOutputLimitError) as live_raised:
            await backend.run('head -c 200 /dev/zero | tr "\\0" y; sleep 30', shell=True)
        assert live_raised.value.stdout == 'y' * 10

        # A 409 while fetching the preview still raises WorkspaceOutputLimitError (never leaks NotRunningError).
        async def fail_preview(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if 'head -c 10 ' in command:
                raise http_error(409, 'sandbox is not running')
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', fail_preview)
        with pytest.raises(WorkspaceOutputLimitError) as no_preview:
            await backend.run('head -c 200 /dev/zero | tr "\\0" z', shell=True)
        assert (no_preview.value.stdout, no_preview.value.stderr) == ('', '')
        await backend.aclose()

    async def test_launch_and_wait_409_recovery(self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        await backend.working_dir()
        sandbox = await backend.get_sandbox()

        # Still-running command polls across multiple `_wait_once` calls without sleeping.
        real_exec = sandbox.exec
        running_once = True

        async def report_running_once(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            nonlocal running_once
            if 'head -c 32 "$D/rc"' in command and running_once:
                running_once = False
                return ExecResult(exit_code=0, stdout='running\n', stderr='', execution_time_ms=0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', report_running_once)
        assert (await backend.run(['echo', 'finished'])).stdout == 'finished\n'
        assert not running_once
        monkeypatch.setattr(sandbox, 'exec', real_exec)

        # Launch 409 resumes and succeeds; persistent launch 409 raises WorkspaceError.
        fake_azure.sandboxes[sandbox.sandbox_id].state = 'Suspended'
        assert (await backend.run(['echo', 'woke'])).stdout == 'woke\n'

        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await backend.run(['true'])

        # Mid-command 409 and transient errors during poll recover and keep observing the same job.
        injected: list[Exception] = [
            http_error(409, 'sandbox is not running'),
            ServiceRequestError('reset'),
            ServiceResponseError('read timeout'),
            http_error(503, 'retry'),
        ]

        async def flaky_wait(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if 'head -c 32 "$D/rc"' in command and injected:
                raise injected.pop(0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', flaky_wait)
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'
        assert not injected

        # Persistent 409 during wait raises public WorkspaceError (never private NotRunningError).
        async def persistent_409_wait(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            if 'head -c 32 "$D/rc"' in command:
                raise http_error(409, 'sandbox is not running')
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', persistent_409_wait)
        with pytest.raises(WorkspaceError, match='stopped while the command was running'):
            await backend.run(['echo', 'lost'])
        await backend.aclose()

    async def test_capture_download_retries_and_integrity(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._CAPTURE_CHUNK_BYTES', 4)
        backend = AzureContainerAppsSandboxBackend()
        await backend.working_dir()
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        # Multi-chunk bounded capture retries transient errors and recovers once on 409.
        injected: list[Exception] = [ServiceResponseError('blip'), http_error(409, 'sandbox is not running')]

        async def flaky_capture(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if 'tail -c +' in command and injected:
                raise injected.pop(0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', flaky_capture)
        assert (await backend.run(['echo', 'recovered'])).stdout == 'recovered\n'
        assert not injected

        # Persistent 409 raises WorkspaceError; 400 propagates as WorkspaceError.
        async def persistent_409_capture(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            if 'tail -c +' in command:
                raise http_error(409, 'sandbox is not running')
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', persistent_409_capture)
        with pytest.raises(WorkspaceError, match='stopped before command output'):
            await backend.run(['echo', 'out'])

        async def refused_capture(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            if 'tail -c +' in command:
                raise http_error(400, 'read refused')
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', refused_capture)
        with pytest.raises(WorkspaceError, match='read refused'):
            await backend.run(['echo', 'err'])

        # Capture file replaced with a symlink before reading is rejected inside the sandbox.
        async def swap_capture_for_symlink(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            if 'tail -c +' in command:
                path = command.split('p=', 1)[1].split(';', 1)[0].strip("'")
                capture_path = anyio.Path(path)
                await capture_path.unlink()
                await capture_path.symlink_to('/dev/null')
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', swap_capture_for_symlink)
        with pytest.raises(WorkspaceError, match='not a regular file'):
            await backend.run(['printf', 'abc'])

        # Invalid base64 or short chunk raises WorkspaceError instead of silently truncating stdout.
        async def bad_b64_capture(
            command: str, *, working_directory: str | None = None, **kwargs: object
        ) -> ExecResult:
            if 'tail -c +' in command:
                return ExecResult(exit_code=0, stdout='not-base64!', stderr='', execution_time_ms=0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', bad_b64_capture)
        with pytest.raises(WorkspaceError, match='Could not decode command output'):
            await backend.run(['printf', 'abc'])

        async def short_capture(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if 'tail -c +' in command:
                return ExecResult(exit_code=0, stdout='YQ==', stderr='', execution_time_ms=0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', short_capture)
        with pytest.raises(WorkspaceError, match='download was incomplete'):
            await backend.run(['printf', 'abc'])
        await backend.aclose()

    async def test_wait_error_states_and_startup_timeout(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_COMMANDS}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        await backend.working_dir()
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        for fake_result, match in (
            (http_error(400, 'poll refused'), 'poll refused'),
            (ExecResult(exit_code=1, stdout='', stderr='disk full', execution_time_ms=0), 'Could not snapshot'),
            (ExecResult(exit_code=0, stdout='gone\n', stderr='', execution_time_ms=0), 'result is lost'),
            (ExecResult(exit_code=0, stdout='done bad 0 0\n', stderr='', execution_time_ms=0), 'not a number'),
            (ExecResult(exit_code=0, stdout='what?\n', stderr='', execution_time_ms=0), 'Unexpected answer'),
        ):

            async def bad_wait(
                command: str,
                _res: Exception | ExecResult = fake_result,
                *,
                working_directory: str | None = None,
                **kwargs: object,
            ) -> ExecResult:
                if 'head -c 32 "$D/rc"' in command:
                    if isinstance(_res, Exception):
                        raise _res
                    return _res
                return await real_exec(command, working_directory=working_directory, **kwargs)

            monkeypatch.setattr(sandbox, 'exec', bad_wait)
            with pytest.raises(WorkspaceError, match=match):
                await backend.run(['true'])

        # Pre-PID supervisor death (`starting` past `_STARTUP_TIMEOUT`) fails instead of polling forever.
        monkeypatch.setattr(f'{_COMMANDS}._STARTUP_TIMEOUT', 0.0)

        async def stuck_starting(command: str, *, working_directory: str | None = None, **kwargs: object) -> ExecResult:
            if 'head -c 32 "$D/rc"' in command:
                return ExecResult(exit_code=0, stdout='starting\n', stderr='', execution_time_ms=0)
            return await real_exec(command, working_directory=working_directory, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', stuck_starting)
        with pytest.raises(WorkspaceError, match='did not publish its process identity'):
            await backend.run(['true'])

        monkeypatch.setattr(sandbox, 'exec', real_exec)
        fake_azure.fail('exec', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Data Owner'):
            await backend.run(['true'])

        throttled = http_error(429, 'slow down')
        fake_azure.fail('exec', throttled)
        with pytest.raises(type(throttled)) as t_raised:
            await backend.run(['true'])
        assert t_raised.value is throttled
        await backend.aclose()


class TestFiles:
    async def test_reads_reject_devices_and_directories(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'empty').write_bytes(b'')
        backend = AzureContainerAppsSandboxBackend()
        assert await backend.read_bytes(str(fake_azure.root / 'empty')) == b''
        with pytest.raises(OSError):
            await backend.read_bytes('/dev/zero')
        with pytest.raises(FileNotFoundError):
            await backend.read_bytes(str(fake_azure.root / 'missing'))
        await backend.aclose()

    async def test_symlink_writes_trailing_newlines_and_loops(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()

        # Dangling link creates its target.
        (fake_azure.root / 'link').symlink_to(fake_azure.root / 'new' / 'target')
        await backend.write_bytes(str(fake_azure.root / 'link'), b'data')
        assert (fake_azure.root / 'new' / 'target').read_bytes() == b'data'

        # Trailing newline in symlink target is preserved (does NOT redirect to sibling symlink without newline).
        protected = fake_azure.root / 'protected'
        protected.write_bytes(b'untouched')
        (fake_azure.root / 'leaf').symlink_to(protected)
        (fake_azure.root / 'entry').symlink_to('leaf\n')
        await backend.write_bytes(str(fake_azure.root / 'entry'), b'safe')
        assert (fake_azure.root / 'leaf\n').read_bytes() == b'safe'
        assert protected.read_bytes() == b'untouched'

        # Exact 40-hop symlink chain ending in a regular file succeeds.
        chain_target = fake_azure.root / 'chain_target'
        chain_target.write_bytes(b'old')
        prev = chain_target
        for idx in range(40):
            hop = fake_azure.root / f'hop_{idx}'
            hop.symlink_to(prev)
            prev = hop
        await backend.write_bytes(str(prev), b'forty')
        assert chain_target.read_bytes() == b'forty'

        # Symlink chains exceeding the 40-link realpath budget via a parent link or intermediate dir link are refused.
        outside = fake_azure.root.parent / f'outside_{fake_azure.root.name}'
        outside.mkdir()
        escaped_target = outside / 'protected'
        escaped_target.write_bytes(b'secret')
        try:
            (fake_azure.root / 'self_dir').symlink_to('.')
            parent_budget_prev: Path = escaped_target
            for idx in range(40):
                hop = fake_azure.root / f'v_hop_{idx}'
                hop.symlink_to(parent_budget_prev)
                parent_budget_prev = hop
            with pytest.raises(OSError, match='does not match the authorized path'):
                await backend.write_bytes(str(fake_azure.root / 'self_dir' / parent_budget_prev.name), b'pwned')
            assert escaped_target.read_bytes() == b'secret'

            (fake_azure.root / 'outdir').symlink_to(outside)
            outdir_prev: Path = Path('outdir') / 'protected'
            for idx in range(40):
                hop = fake_azure.root / f'o_hop_{idx}'
                hop.symlink_to(outdir_prev)
                outdir_prev = hop
            with pytest.raises(OSError, match='does not match the authorized path'):
                await backend.write_bytes(str(outdir_prev), b'pwned')
            assert escaped_target.read_bytes() == b'secret'
        finally:
            escaped_target.unlink(missing_ok=True)
            outside.rmdir()

        # Link to directory -> IsADirectoryError naming the link.
        subdir = fake_azure.root / 'subdir'
        subdir.mkdir()
        dir_link = fake_azure.root / 'dir_link'
        dir_link.symlink_to(subdir)
        with pytest.raises(IsADirectoryError) as dir_raised:
            await backend.write_bytes(str(dir_link), b'data')
        assert repr(str(dir_link)) in str(dir_raised.value)

        # Link to file/child and file/../sibling both raise NotADirectoryError without touching sibling.
        (fake_azure.root / 'file').write_bytes(b'')
        bad_link = fake_azure.root / 'bad_link'
        bad_link.symlink_to(fake_azure.root / 'file' / 'child')
        with pytest.raises(NotADirectoryError) as nd_raised:
            await backend.write_bytes(str(bad_link), b'data')
        assert repr(str(bad_link)) in str(nd_raised.value)

        sibling = fake_azure.root / 'sibling'
        sibling.write_bytes(b'original')
        tricky_link = fake_azure.root / 'tricky_link'
        tricky_link.symlink_to('file/../sibling')
        with pytest.raises(NotADirectoryError):
            await backend.write_bytes(str(tricky_link), b'overwritten')
        assert sibling.read_bytes() == b'original'

        # Symlink loop raises OSError on write.
        (fake_azure.root / 'a').symlink_to(fake_azure.root / 'b')
        (fake_azure.root / 'b').symlink_to(fake_azure.root / 'a')
        with pytest.raises(OSError, match='symbolic links'):
            await backend.write_bytes(str(fake_azure.root / 'a'), b'data')

        # Failing `readlink` re-raises original symlink error instead of writing to an empty path.
        good_target = fake_azure.root / 'good_target'
        good_target.write_bytes(b'')
        good_link = fake_azure.root / 'good_link'
        good_link.symlink_to(good_target)
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        async def fail_readlink(command: str, **kwargs: object) -> ExecResult:
            return ExecResult(exit_code=1, stdout='', stderr='readlink failed', execution_time_ms=0)

        monkeypatch.setattr(sandbox, 'exec', fail_readlink)
        with pytest.raises(OSError, match='symbolic links'):
            await backend.write_bytes(str(good_link), b'data')
        monkeypatch.setattr(sandbox, 'exec', real_exec)
        await backend.aclose()

    async def test_write_error_classification(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        good_target = fake_azure.root / 'good_target'
        good_target.write_bytes(b'')
        good_link = fake_azure.root / 'good_link'
        good_link.symlink_to(good_target)

        # Unclassified error and gone-sandbox error on retried symlink write propagate directly.
        fake_azure.fail('write_file', http_error(400, 'too many levels of symbolic links'), http_error(413, 'too big'))
        with pytest.raises(WorkspaceError, match='too big'):
            await backend.write_bytes(str(good_link), b'data')

        # Auth/gone error on initial or retried symlink write propagates directly without shell classification.
        fake_azure.fail('write_file', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Data Owner'):
            await backend.write_bytes(str(good_target), b'data')

        fake_azure.fail(
            'write_file',
            http_error(400, 'too many levels of symbolic links'),
            authentication_error(),
        )
        with pytest.raises(WorkspaceUnavailableError, match='Data Owner'):
            await backend.write_bytes(str(good_link), b'data')

        # Non-symlink OSError and non-symlink path reporting symlink error both re-raise directly.
        fake_azure.fail('write_file', http_error(400, 'open /x: permission denied'))
        with pytest.raises(PermissionError):
            await backend.write_bytes(str(good_target), b'data')

        fake_azure.fail('write_file', http_error(400, 'open /x: too many levels of symbolic links'))
        with pytest.raises(OSError, match='symbolic links'):
            await backend.write_bytes(str(good_target), b'data')

        # FIFO write drops connection and classifies as OSError; real network error propagates if shell fails.
        os.mkfifo(fake_azure.root / 'fifo')
        with pytest.raises(OSError, match='Not a regular file'):
            await backend.write_bytes(str(fake_azure.root / 'fifo'), b'data')

        net_err = ServiceRequestError('dropped')
        fake_azure.fail('write_file', net_err)
        fake_azure.fail('exec', RuntimeError('unreachable'))
        with pytest.raises(ServiceRequestError) as net_raised:
            await backend.write_bytes(str(fake_azure.root / 'net'), b'x')
        assert net_raised.value is net_err

        # Filename containing "file exists" does not misclassify an unrelated 413 error.
        fake_azure.fail('write_file', http_error(413, 'write /tmp/file exists: payload too large'))
        with pytest.raises(WorkspaceError, match='payload too large'):
            await backend.write_bytes(str(fake_azure.root / 'file exists'), b'x')
        await backend.aclose()

    async def test_remove_trailing_newlines_and_symlink_safety(self, fake_azure: FakeAzure) -> None:
        # Workspace under a directory whose name ends with a newline: root guard refuses deleting its ancestor.
        nl_parent = fake_azure.root / 'a\n'
        nl_ws = nl_parent / 'ws'
        nl_ws.mkdir(parents=True)
        backend = AzureContainerAppsSandboxBackend(working_dir=str(nl_ws))
        with pytest.raises(ValueError, match='workspace root or its ancestor'):
            await backend.remove(str(nl_parent))
        assert nl_ws.is_dir()

        # Removing a symlink removes only the link, leaving the target directory intact.
        target_dir = nl_ws / 'target_dir'
        target_dir.mkdir()
        (target_dir / 'keep').write_bytes(b'kept')
        dir_link = nl_ws / 'dir_link'
        dir_link.symlink_to(target_dir)
        await backend.remove(str(dir_link))
        assert not dir_link.is_symlink() and (target_dir / 'keep').read_bytes() == b'kept'
        await backend.aclose()

    async def test_404_probe_distinguishes_deleted_sandbox_and_propagates_errors(self, fake_azure: FakeAzure) -> None:
        f = fake_azure.root / 'note'
        f.write_bytes(b'hi')
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()

        # File API 404 probes sandbox existence; auth or 503 on probe propagates instead of FileNotFoundError.
        fake_azure.fail('read_file', ResourceNotFoundError(message='missing'))
        fake_azure.fail('get', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Data Owner'):
            await backend.read_bytes(str(f))

        boom = http_error(503, 'service unavailable')
        fake_azure.fail('read_file', ResourceNotFoundError(message='missing'))
        fake_azure.fail('get', boom)
        with pytest.raises(type(boom)) as raised:
            await backend.read_bytes(str(f))
        assert raised.value is boom

        # File deleted between probe and `read_file` on a running sandbox raises FileNotFoundError.
        real_read = sandbox.read_file

        async def vanish_on_read(path: str, *, container_name: str | None = None, **kwargs: object) -> bytes:
            return await real_read(str(fake_azure.root / 'vanished'), container_name=container_name, **kwargs)

        sandbox.read_file = vanish_on_read
        with pytest.raises(FileNotFoundError):
            await backend.read_bytes(str(f))
        sandbox.read_file = real_read

        # Sandbox deleted between probe and `read_file` raises WorkspaceUnavailableError (via `_sandbox_exists`).
        fake_azure.fail('read_file', ResourceNotFoundError(message='sandbox not found'))
        fake_azure.fail('get', ResourceNotFoundError(message='sandbox not found'))
        with pytest.raises(WorkspaceUnavailableError):
            await backend.read_bytes(str(f))

        # Deleted sandbox before probe also raises WorkspaceUnavailableError.
        fake_azure.sandboxes.pop(sandbox.sandbox_id)
        with pytest.raises(WorkspaceUnavailableError):
            await backend.read_bytes(str(f))
        await backend.aclose()
