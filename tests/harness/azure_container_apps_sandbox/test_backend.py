"""Simple, focused `AzureContainerAppsSandboxBackend` tests beyond `WorkspaceBackendSuite`."""

from __future__ import annotations

import json
import os
import types
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import anyio
import pytest
from azure.containerapps.sandbox.aio import SandboxGroupClient
from azure.containerapps.sandbox.models import ExecResult
from azure.core.credentials import AccessToken
from azure.core.exceptions import HttpResponseError, ResourceNotFoundError, ServiceRequestError, ServiceResponseError
from azure.core.pipeline.transport import AsyncHttpTransport
from azure.core.rest import AsyncHttpResponse, HttpRequest

from pydantic_ai.exceptions import UserError
from pydantic_ai.workspaces import (
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .fake_azure import FakeAzure, authentication_error, http_error

pytestmark = [
    pytest.mark.anyio(backends=['asyncio']),
    pytest.mark.skipif(os.name != 'posix', reason='the fake runs commands on a POSIX host'),
]

_BACKEND = 'pydantic_ai_harness.azure_container_apps_sandbox._backend'


def _ref(sandbox_id: str) -> WorkspaceRef:
    return WorkspaceRef(provider='azure-container-apps', id=sandbox_id)


# ---------------------------------------------------------------------------
# Tiny in-memory transport for testing the real `SandboxGroupClient` pipeline
# ---------------------------------------------------------------------------


class _StubCredential:  # pragma: no cover - minimal transport double
    async def get_token(self, *scopes: str, **kwargs: Any) -> AccessToken:
        return AccessToken('test-token', 9_999_999_999)

    async def close(self) -> None:
        pass


class _StubResponse(AsyncHttpResponse):  # pragma: no cover - minimal transport double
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

    def json(self) -> Any:
        return json.loads(self._body.decode('utf-8'))

    def raise_for_status(self) -> None:
        pass

    async def read(self) -> bytes:
        return self._body

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> _StubResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        pass

    async def iter_bytes(self, **kwargs: Any) -> AsyncIterator[bytes]:  # pragma: no cover
        yield self._body

    async def iter_raw(self, **kwargs: Any) -> AsyncIterator[bytes]:  # pragma: no cover
        yield self._body


class _StubTransport(AsyncHttpTransport[HttpRequest, AsyncHttpResponse]):  # pragma: no cover - minimal transport double
    def __init__(self, handler: Callable[[HttpRequest], tuple[int, bytes]]) -> None:
        self._handler = handler
        self.requests: list[HttpRequest] = []

    async def send(self, request: HttpRequest, **kwargs: Any) -> AsyncHttpResponse:
        self.requests.append(request)
        status, body = self._handler(request)
        return _StubResponse(request, status, body)

    async def open(self) -> None:
        pass

    async def close(self) -> None:
        pass

    async def __aenter__(self) -> _StubTransport:
        return self

    async def __aexit__(self, *args: Any) -> None:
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


# ---------------------------------------------------------------------------
# Lifecycle & creation
# ---------------------------------------------------------------------------


class TestCreate:
    async def test_a_new_sandbox_gets_the_configured_options(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(
            cpu='2000m', memory='4096Mi', auto_suspend_seconds=900, auto_suspend_mode='Disk'
        )
        await backend.working_dir()
        assert backend.ref is not None
        create_kwargs = fake_azure.sandboxes[backend.ref.id].create_kwargs
        assert create_kwargs['disk'] == 'ubuntu'
        assert create_kwargs['cpu'] == '2000m'
        assert create_kwargs['memory'] == '4096Mi'
        assert create_kwargs['auto_suspend_seconds'] == 900
        assert create_kwargs['auto_suspend_mode'] == 'Disk'
        assert create_kwargs['retry_total'] == 0
        assert create_kwargs['labels']['pydantic-ai-create'].startswith('pydantic-ai-')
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
        if expected['snapshot_id'] is not None:
            assert 'labels' not in create_kwargs and 'cpu' not in create_kwargs
        await backend.aclose()

    @pytest.mark.parametrize(
        ('kwargs', 'match'),
        [
            ({'disk': 'ubuntu', 'snapshot_id': 'snap-1'}, 'at most one of'),
            ({'disk_id': ''}, 'disk_id'),
            ({'snapshot_id': 'snap-1', 'cpu': '2000m'}, 'Cannot combine `snapshot_id`'),
            ({'snapshot_id': 'snap-1', 'auto_suspend_mode': 'Disk'}, 'Cannot combine `snapshot_id`'),
            ({'auto_suspend_seconds': 0}, 'auto_suspend_seconds'),
            ({'auto_suspend_seconds': True}, 'auto_suspend_seconds'),
            ({'auto_suspend_mode': 'Hibernate'}, 'auto_suspend_mode'),
        ],
    )
    def test_invalid_create_options_are_refused(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            AzureContainerAppsSandboxBackend(**kwargs)

    async def test_creating_sandbox_waits_for_running(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._STATE_POLL_INTERVAL', 0.01)
        fake_azure.initial_states = ['Creating', 'Starting']
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        assert not fake_azure.sandboxes[sandbox.sandbox_id].pending_states
        assert backend.ref == _ref(sandbox.sandbox_id)
        assert len(fake_azure.sandboxes) == 1
        await backend.aclose()

    async def test_a_refused_create_is_unavailable(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('create_sandbox', http_error(400, 'disk image "nope" not found'))
        with pytest.raises(WorkspaceUnavailableError, match='disk image "nope" not found'):
            await AzureContainerAppsSandboxBackend(disk='nope').get_sandbox()

    @pytest.mark.parametrize('status', [429, 503])
    async def test_a_transient_create_failure_propagates(self, fake_azure: FakeAzure, status: int) -> None:
        error = http_error(status, 'try again')
        fake_azure.fail('create_sandbox', error)
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(type(error)) as raised:
            await backend.get_sandbox()
        assert raised.value is error
        # A retry on the same backend reuses the open owned client and succeeds.
        assert (await backend.get_sandbox()).sandbox_id in fake_azure.sandboxes
        await backend.aclose()

    async def test_rejected_credentials_name_the_role(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('create_sandbox', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend().get_sandbox()

    async def test_working_dir_is_made_in_a_new_sandbox_and_reports_failure(self, fake_azure: FakeAzure) -> None:
        directory = fake_azure.root / 'work' / 'tree'
        backend = AzureContainerAppsSandboxBackend(working_dir=str(directory))
        assert await backend.working_dir() == str(directory)
        assert directory.is_dir()
        await backend.aclose()

        # A 409 during pending working_dir creation resumes once and succeeds; persistent 409 becomes WorkspaceError.
        dir2 = fake_azure.root / 'work2'
        backend2 = AzureContainerAppsSandboxBackend(working_dir=str(dir2))
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'))
        assert await backend2.working_dir() == str(dir2)
        await backend2.aclose()

        backend3 = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root / 'work3'))
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await backend3.get_sandbox()
        await backend3.aclose()

        (fake_azure.root / 'file').write_bytes(b'')
        bad = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root / 'file' / 'work'))
        with pytest.raises(WorkspaceError, match='Could not create working_dir'):
            await bad.run(['true'])
        await bad.aclose()

    async def test_ambiguous_create_reconciles_existing_sandbox_by_label(self, fake_azure: FakeAzure) -> None:
        other_id = fake_azure.add()
        group = fake_azure.group()
        real_create = group.create_sandbox

        async def create_then_timeout(**kwargs: Any) -> Any:
            # Simulate Azure creating the sandbox before the response times out.
            await real_create(**kwargs)
            raise TimeoutError('response timed out')

        group.create_sandbox = create_then_timeout
        backend = AzureContainerAppsSandboxBackend(client=group)
        with pytest.raises(TimeoutError):
            await backend.get_sandbox()
        assert len(fake_azure.sandboxes) == 2 and backend.ref is None

        # Retry reconciles by label (ignoring unrelated sandboxes) instead of creating a duplicate.
        sandbox = await backend.get_sandbox()
        assert len(fake_azure.sandboxes) == 2 and sandbox.sandbox_id != other_id
        assert backend.ref == _ref(sandbox.sandbox_id)

        # A failing reconciliation lookup propagates instead of issuing a duplicate create POST.
        backend2 = AzureContainerAppsSandboxBackend()
        fake_azure.fail('create_sandbox', TimeoutError('timed out'))
        with pytest.raises(TimeoutError):
            await backend2.get_sandbox()
        fake_azure.fail('list_sandboxes', RuntimeError('list failed'))
        with pytest.raises(RuntimeError, match='list failed'):
            await backend2.get_sandbox()
        fake_azure.fail('list_sandboxes', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await backend2.get_sandbox()
        # Once reconciliation succeeds (finding none), create proceeds cleanly.
        await backend2.get_sandbox()
        assert backend2.ref is not None
        await backend2.aclose()

    async def test_reconstructed_backend_reconciles_replay_stable_create_token(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}.workspace_create_token', lambda: 'durable-token-1')
        monkeypatch.setattr('pydantic_ai_harness._workspace_provider.workspace_create_token', lambda: 'durable-token-1')
        group = fake_azure.group()
        real_create = group.create_sandbox

        async def create_then_drop(**kwargs: Any) -> Any:
            await real_create(**kwargs)
            raise TimeoutError('lost reply')

        group.create_sandbox = create_then_drop
        first = AzureContainerAppsSandboxBackend(client=group)
        with pytest.raises(TimeoutError):
            await first.get_sandbox()
        assert len(fake_azure.sandboxes) == 1

        # A freshly constructed backend (e.g. Temporal activity retry) reconciles by the replay-stable label.
        group.create_sandbox = real_create
        reconstructed = AzureContainerAppsSandboxBackend(client=group)
        sandbox = await reconstructed.get_sandbox()
        assert len(fake_azure.sandboxes) == 1
        assert reconstructed.ref == _ref(sandbox.sandbox_id)

        # If the previously labeled sandbox is Deleting, reconciliation skips it and creates a fresh one.
        fake_azure.sandboxes[sandbox.sandbox_id].state = 'Deleting'
        third = AzureContainerAppsSandboxBackend(client=group)
        replacement = await third.get_sandbox()
        assert replacement.sandbox_id != sandbox.sandbox_id and len(fake_azure.sandboxes) == 2


class TestAttachAndLifecycle:
    def test_bad_refs_are_refused(self) -> None:
        with pytest.raises(ValueError):
            AzureContainerAppsSandboxBackend(ref=WorkspaceRef(provider='e2b', id='x'))
        with pytest.raises(ValueError, match='cannot be empty'):
            AzureContainerAppsSandboxBackend(ref=_ref(' '))

    @pytest.mark.parametrize('state', [None, 'Failed', 'Deleting', 'UnknownState'])
    async def test_a_sandbox_that_cannot_run_is_unavailable(self, fake_azure: FakeAzure, state: str | None) -> None:
        sandbox_id = 'sbx-gone' if state is None else fake_azure.add(state)
        with pytest.raises(WorkspaceUnavailableError, match=sandbox_id):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()
        assert fake_azure.sandboxes.keys() == ({sandbox_id} if state else set())

    async def test_stopping_sandbox_waits_then_resumes(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._STATE_POLL_INTERVAL', 0.01)
        sandbox_id = fake_azure.add('Suspended', pending_states=['Stopping'])
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id))
        await backend.get_sandbox()
        assert fake_azure.sandboxes[sandbox_id].resumes == 1
        await backend.aclose()

    async def test_lifecycle_timeout_raises_timeout_error(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._LIFECYCLE_TIMEOUT', 0.05)
        monkeypatch.setattr(f'{_BACKEND}._STATE_POLL_INTERVAL', 0.01)
        sandbox_id = fake_azure.add('Creating')
        with pytest.raises(TimeoutError, match=sandbox_id):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

    async def test_ensure_running_errors_map_to_unavailable(self, fake_azure: FakeAzure) -> None:
        sandbox_id = fake_azure.add('Suspended')
        fake_azure.fail('get', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

        fake_azure.fail('ensure_running', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

        fake_azure.fail('ensure_running', ResourceNotFoundError(message='gone'))
        with pytest.raises(WorkspaceUnavailableError, match=sandbox_id):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

        fake_azure.fail('ensure_running', RuntimeError('administratively disabled'))
        with pytest.raises(WorkspaceUnavailableError, match='administratively disabled'):
            await AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id)).get_sandbox()

    async def test_ensure_running_racing_transitional_state_keeps_polling(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._STATE_POLL_INTERVAL', 0.01)
        sandbox_id = fake_azure.add('Suspended')
        fake_azure.fail('ensure_running', RuntimeError("Sandbox is in unexpected state 'Starting'."))
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id))
        await backend.get_sandbox()
        assert fake_azure.sandboxes[sandbox_id].resumes == 1
        await backend.aclose()

    async def test_problem_details_409_triggers_resume(self, fake_azure: FakeAzure) -> None:
        sandbox_id = fake_azure.add('Running')
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id))
        await backend.get_sandbox()

        req = HttpRequest('POST', 'https://management.westeurope.azuredevcompute.io/exec')
        # ProblemDetails with `detail: sandbox is stopped` triggers resume (non-string fields ignored).
        err = HttpResponseError(
            message='Conflict', response=_StubResponse(req, 409, b'{"detail": "sandbox is stopped", "title": 123}')
        )
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        fake_azure.fail('exec', err)
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 1

        # Non-JSON and non-object 409 responses do not crash error inspection.
        for payload in (b'not json', b'[]'):
            bad_json = HttpResponseError(message='Conflict', response=_StubResponse(req, 409, payload))
            fake_azure.fail('exec', bad_json)
            with pytest.raises(WorkspaceError):
                await backend.exists('/')
        await backend.aclose()

    async def test_suspended_sandbox_resumes_on_idle_and_on_409_conflict(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        now = [1000.0]
        monkeypatch.setattr(f'{_BACKEND}.time', types.SimpleNamespace(monotonic=lambda: now[0]))
        sandbox_id = fake_azure.add('Suspended')
        backend = AzureContainerAppsSandboxBackend(ref=_ref(sandbox_id), auto_suspend_seconds=60)
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 1

        # Stopped externally inside the idle window: 409 triggers resume and one retry.
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        now[0] += 10
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 2
        assert fake_azure.not_running_rejections == 1

        # Idle past auto_suspend_seconds proactively resumes BEFORE calling exec (no 409 rejection).
        fake_azure.sandboxes[sandbox_id].state = 'Suspended'
        now[0] += 61
        assert await backend.exists('/')
        assert fake_azure.sandboxes[sandbox_id].resumes == 3
        assert fake_azure.not_running_rejections == 1

        # Persistent 409 even after resume surfaces as WorkspaceError (no infinite retry).
        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await backend.exists('/')
        await backend.aclose()

    async def test_missing_working_dir_on_attached_sandbox(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(ref=_ref(fake_azure.add()), working_dir='/nonexistent/pydantic-ai')
        # Absolute filesystem ops still work even when working_dir does not exist yet.
        assert await backend.exists('/')
        with pytest.raises(WorkspaceError, match='does not exist'):
            await backend.run(['true'])
        with pytest.raises(WorkspaceError, match='Could not determine the working directory'):
            await backend.working_dir()
        await backend.aclose()


# ---------------------------------------------------------------------------
# Real SDK pipeline tests (via in-memory AsyncHttpTransport)
# ---------------------------------------------------------------------------


class TestRealSdkPipeline:
    async def test_create_503_and_destroy_403_do_not_retry(self) -> None:
        group, transport = _real_group(lambda req: (503, b'{"message":"overloaded"}'))
        async with group:
            with pytest.raises(Exception):
                await AzureContainerAppsSandboxBackend(client=group).get_sandbox()
        assert len(transport.requests) == 1

        group2, transport2 = _real_group(lambda req: (403, b'{"message":"forbidden"}'))
        async with group2:
            with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
                await AzureContainerAppsSandbox[None](client=group2).destroy(_ref('sbx-1'))
        assert len(transport2.requests) == 1

    async def test_creating_then_running_and_streamed_write_on_real_sdk(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(f'{_BACKEND}._STATE_POLL_INTERVAL', 0.01)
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
            return 200, b'{}'  # pragma: no cover

        group, _ = _real_group(handler)
        async with group:
            backend = AzureContainerAppsSandboxBackend(client=group)
            await backend.write_bytes('/tmp/hello.txt', b'hello-stream')
            assert backend.ref == _ref('sbx-real')
            assert uploaded == [b'hello-stream']


# ---------------------------------------------------------------------------
# Client ownership & teardown
# ---------------------------------------------------------------------------


class TestClient:
    async def test_env_config_and_reopen_after_aclose(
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
        backend2 = AzureContainerAppsSandboxBackend()
        await backend2.get_sandbox()
        assert fake_azure.groups[-1].endpoint == 'https://sandboxes.example'
        await backend2.aclose()

    async def test_missing_env_and_failed_build_close_credential(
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

    async def test_passed_client_is_left_open(self, fake_azure: FakeAzure) -> None:
        group = fake_azure.group()
        backend = AzureContainerAppsSandboxBackend(client=group)
        await backend.get_sandbox()
        await backend.aclose()
        assert group.close_calls == 0 and fake_azure.credentials == []

    async def test_concurrent_aclose_closes_once_and_does_not_interrupt_operations(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(backend.aclose)
            tasks.start_soon(backend.aclose)
            tasks.start_soon(backend.exists, '/')
        assert fake_azure.groups[0].close_calls == 1
        await backend.aclose()

    async def test_failing_and_stalled_closes_still_close_credential(
        self, fake_azure: FakeAzure, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.fail('close', RuntimeError('connection reset'))
        await backend.aclose()
        assert 'connection reset' in caplog.text and fake_azure.credentials[0].close_calls == 1

        backend2 = AzureContainerAppsSandboxBackend()
        await backend2.get_sandbox()
        monkeypatch.setattr(f'{_BACKEND}._TEARDOWN_TIMEOUT', 0.05)
        monkeypatch.setattr(fake_azure.groups[-1], 'close', anyio.sleep_forever)
        await backend2.aclose()
        assert 'did not complete within 0.05s' in caplog.text
        assert fake_azure.credentials[-1].close_calls == 1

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
        assert fake_azure.groups[0].close_calls == 1
        # Deferred close is one-shot: a later `get_sandbox()` on a standalone backend stays open until `aclose()`.
        sandbox = await backend.get_sandbox()
        assert not fake_azure.groups[-1].closed
        assert (await sandbox.get()).state == 'Running'
        await backend.aclose()
        assert fake_azure.groups[-1].close_calls == 1

    async def test_trio_is_refused(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()

        async def operate() -> None:
            await backend.get_sandbox()

        with pytest.raises(UserError, match='asyncio'):
            await anyio.to_thread.run_sync(lambda: anyio.run(operate, backend='trio'))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


class TestCommands:
    async def test_env_layers_and_preserves_non_identifier_keys(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend(env={'A': 'backend', 'B': 'backend', 'sample-key': 'kept'})
        result = await backend.run('printf %s-%s "$A" "$B"', shell=True, env={'B': 'command'})
        assert result.stdout == 'backend-command'

        direct = await backend.run(['python3', '-c', 'import os; print(os.environ["sample-key"])'])
        assert direct.stdout.strip() == 'kept'
        await backend.aclose()

    async def test_nul_in_shell_command_is_refused_before_create(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(ValueError, match='NUL'):
            await backend.run('echo hi\x00', shell=True)
        assert fake_azure.sandboxes == {}

    async def test_an_image_without_setsid_is_refused_before_the_command_starts(
        self, fake_azure: FakeAzure, tmp_path: Path
    ) -> None:
        tools = tmp_path / 'bin'
        tools.mkdir()
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        fake_azure.path = str(tools)
        with pytest.raises(WorkspaceError, match='no `setsid`'):
            await backend.run('touch started', shell=True)
        assert not (fake_azure.root / 'started').exists()
        await backend.aclose()

    async def test_timeout_keeps_partial_output_and_handles_corrupt_tail(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(WorkspaceTimeoutError) as raised:
            await backend.run('printf started; printf oops >&2; sleep 30', shell=True, timeout=1)
        assert (raised.value.stdout, raised.value.stderr) == ('started', 'oops')

        # Even if the direct child dies on SIGTERM while a descendant ignores SIGTERM, SIGKILL kills the descendant.
        pid_file = fake_azure.root / 'descendant.pid'
        with pytest.raises(WorkspaceTimeoutError):
            await backend.run(
                f'sh -c \'trap "" TERM; echo $$ > {pid_file}; exec sleep 30\' & exec sleep 30',
                shell=True,
                timeout=0.5,
            )
        descendant_pid = int(pid_file.read_text().strip())
        with pytest.raises(ProcessLookupError):
            os.kill(descendant_pid, 0)

        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        async def corrupt_stop(command: str, **kwargs: Any) -> ExecResult:
            if ': > "$D/stop"' in command:
                await real_exec(command, **kwargs)
                return ExecResult(exit_code=0, stdout='aGk=\nnot base64!\n', stderr='', execution_time_ms=0)
            return await real_exec(command, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', corrupt_stop)
        with pytest.raises(WorkspaceTimeoutError) as raised2:
            await backend.run('sleep 30', shell=True, timeout=0.5)
        assert (raised2.value.stdout, raised2.value.stderr) == ('hi', '')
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

    async def test_polling_retries_transient_error_and_handles_still_running(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_BACKEND}._WAIT_SECONDS', 0)
        backend = AzureContainerAppsSandboxBackend()
        await backend.get_sandbox()
        # First two polls fail with transient ServiceRequestError and 503 -> both retried cleanly.
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec
        # Wait returning 'running' polls again until the command exits.
        assert (await backend.run('sleep 0.2; echo finished', shell=True)).stdout == 'finished\n'

        failures: list[Exception] = [
            ServiceRequestError('connection reset'),
            ServiceResponseError('read timeout'),
            http_error(503, 'retry'),
        ]

        async def flaky_poll(command: str, **kwargs: Any) -> ExecResult:
            if 'echo running' in command and failures:
                raise failures.pop(0)
            return await real_exec(command, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', flaky_poll)
        result = await backend.run(['echo', 'recovered'])
        assert not failures and result.stdout == 'recovered\n'

        # Snapshot failure (nonzero exit from poll script) surfaces as WorkspaceError instead of truncated output.
        async def fail_snapshot(command: str, **kwargs: Any) -> ExecResult:
            if 'echo running' in command:
                return ExecResult(exit_code=1, stdout='', stderr='disk full', execution_time_ms=0)
            return await real_exec(command, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', fail_snapshot)
        with pytest.raises(WorkspaceError, match='Could not snapshot command output'):
            await backend.run(['echo', 'x'])

        # Non-transient error during polling stops the command and propagates.
        async def bad_poll(command: str, **kwargs: Any) -> ExecResult:
            if 'echo running' in command:
                raise http_error(400, 'poll refused')
            return await real_exec(command, **kwargs)

        monkeypatch.setattr(sandbox, 'exec', bad_poll)
        with pytest.raises(WorkspaceError, match='poll refused'):
            await backend.run('sleep 10', shell=True)
        await backend.aclose()

    async def test_unexpected_wait_answer_and_damaged_status(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()
        real_exec = sandbox.exec

        for answer, match in (
            ('what?\n', 'Unexpected answer'),
            ('gone\n', 'result is lost'),
            ('done nope 0 0\n', 'not a number'),
        ):

            async def tampered(command: str, _ans: str = answer, **kwargs: Any) -> ExecResult:
                if 'echo running' in command:
                    return ExecResult(exit_code=0, stdout=_ans, stderr='', execution_time_ms=0)
                return await real_exec(command, **kwargs)

            monkeypatch.setattr(sandbox, 'exec', tampered)
            with pytest.raises(WorkspaceError, match=match):
                await backend.run(['true'])
        await backend.aclose()

    async def test_run_resumes_on_409_and_propagates_auth_and_throttling(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()

        fake_azure.sandboxes[sandbox.sandbox_id].state = 'Suspended'
        res = await backend.run(['echo', 'woke'])
        assert res.stdout == 'woke\n'

        fake_azure.fail('exec', http_error(409, 'sandbox is not running'), http_error(409, 'sandbox is not running'))
        with pytest.raises(WorkspaceError, match='is not running'):
            await backend.run(['true'])

        fake_azure.fail('exec', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await backend.run(['true'])

        fake_azure.fail('exec', http_error(400, 'bad request'))
        with pytest.raises(WorkspaceError, match='bad request'):
            await backend.run(['true'])

        throttled = http_error(429, 'slow down')
        fake_azure.fail('exec', throttled)
        with pytest.raises(type(throttled)) as raised:
            await backend.run(['true'])
        assert raised.value is throttled
        await backend.aclose()


# ---------------------------------------------------------------------------
# Filesystem
# ---------------------------------------------------------------------------


class TestFiles:
    async def test_empty_file_vs_device_and_missing_path(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'empty').write_bytes(b'')
        backend = AzureContainerAppsSandboxBackend()
        assert await backend.read_bytes(str(fake_azure.root / 'empty')) == b''
        with pytest.raises(OSError, match='Not a regular file'):
            await backend.read_bytes('/dev/zero')
        with pytest.raises(FileNotFoundError):
            await backend.read_bytes(str(fake_azure.root / 'missing'))
        await backend.aclose()

    async def test_symlink_writes_loops_and_40_link_chain(self, fake_azure: FakeAzure) -> None:
        backend = AzureContainerAppsSandboxBackend()

        # Dangling link creates its target.
        (fake_azure.root / 'link').symlink_to(fake_azure.root / 'new' / 'target')
        await backend.write_bytes(str(fake_azure.root / 'link'), b'data')
        assert (fake_azure.root / 'new' / 'target').read_bytes() == b'data'
        assert (fake_azure.root / 'link').is_symlink()

        # Failed write through a link to a directory or missing parent names the link.
        subdir = fake_azure.root / 'subdir'
        subdir.mkdir()
        dir_link = fake_azure.root / 'dir_link'
        dir_link.symlink_to(subdir)
        with pytest.raises(IsADirectoryError) as dir_raised:
            await backend.write_bytes(str(dir_link), b'data')
        assert repr(str(dir_link)) in str(dir_raised.value)

        # Unclassified error on the retried write through a link re-raises directly.
        good_target = fake_azure.root / 'good_target'
        good_target.write_bytes(b'')
        good_link = fake_azure.root / 'good_link'
        good_link.symlink_to(good_target)
        fake_azure.fail('write_file', http_error(400, 'too many levels of symbolic links'), http_error(413, 'too big'))
        with pytest.raises(WorkspaceError, match='too big'):
            await backend.write_bytes(str(good_link), b'data')

        (fake_azure.root / 'file').write_bytes(b'')
        bad_link = fake_azure.root / 'bad_link'
        bad_link.symlink_to(fake_azure.root / 'file' / 'child')
        with pytest.raises(NotADirectoryError) as raised:
            await backend.write_bytes(str(bad_link), b'data')
        assert repr(str(bad_link)) in str(raised.value)

        # Symlink loop raises OSError on stat and write.
        (fake_azure.root / 'a').symlink_to(fake_azure.root / 'b')
        (fake_azure.root / 'b').symlink_to(fake_azure.root / 'a')
        with pytest.raises(OSError, match='symbolic links'):
            await backend.stat(str(fake_azure.root / 'a'))
        with pytest.raises(OSError, match='symbolic links'):
            await backend.write_bytes(str(fake_azure.root / 'a'), b'data')

        # Valid chain of exactly 40 symlinks resolves cleanly.
        target = fake_azure.root / 'chain_end'
        target.write_bytes(b'ok')
        prev = target
        for i in range(40):
            nxt = fake_azure.root / f'chain_{i}'
            nxt.symlink_to(prev)
            prev = nxt
        assert (await backend.stat(str(prev))).size == 2
        await backend.aclose()

    async def test_writing_a_fifo_and_filename_not_misclassified(self, fake_azure: FakeAzure) -> None:
        os.mkfifo(fake_azure.root / 'fifo')
        backend = AzureContainerAppsSandboxBackend()
        with pytest.raises(OSError, match='Not a regular file'):
            await backend.write_bytes(str(fake_azure.root / 'fifo'), b'data')

        # A real network error when shell classification also fails propagates unchanged.
        net_error = ServiceRequestError('connection dropped')
        fake_azure.fail('write_file', net_error)
        fake_azure.fail('exec', RuntimeError('shell unreachable'))
        with pytest.raises(ServiceRequestError) as net_raised:
            await backend.write_bytes(str(fake_azure.root / 'net'), b'x')
        assert net_raised.value is net_error

        # A filename containing "file exists" does not misclassify an unrelated 413 error.
        fake_azure.fail('write_file', http_error(413, 'write /tmp/file exists: payload too large'))
        with pytest.raises(WorkspaceError, match='payload too large'):
            await backend.write_bytes(str(fake_azure.root / 'file exists'), b'x')
        await backend.aclose()

    async def test_404_probe_distinguishes_deleted_sandbox_and_propagates_probe_errors(
        self, fake_azure: FakeAzure
    ) -> None:
        backend = AzureContainerAppsSandboxBackend()
        sandbox = await backend.get_sandbox()

        # Probe failure (503 / auth) propagates instead of turning into FileNotFoundError.
        fake_azure.fail('get', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Container Apps SandboxGroup Data Owner'):
            await backend.stat(str(fake_azure.root / 'missing'))

        boom = http_error(503, 'service unavailable')
        fake_azure.fail('get', boom)
        with pytest.raises(type(boom)) as raised:
            await backend.stat(str(fake_azure.root / 'missing'))
        assert raised.value is boom

        # Deleted sandbox raises WorkspaceUnavailableError.
        fake_azure.fail('stat_file', ResourceNotFoundError(message='sandbox not found'))
        fake_azure.sandboxes.pop(sandbox.sandbox_id)
        with pytest.raises(WorkspaceUnavailableError):
            await backend.stat('/')
        await backend.aclose()

    async def test_list_dir_propagates_non_dangling_errors_without_exception_group(self, fake_azure: FakeAzure) -> None:
        (fake_azure.root / 'target').write_bytes(b'hi')
        (fake_azure.root / 'link').symlink_to(fake_azure.root / 'target')
        (fake_azure.root / 'dangling').symlink_to(fake_azure.root / 'missing_target')
        (fake_azure.root / 'notdir_link').symlink_to(fake_azure.root / 'target' / 'child')
        backend = AzureContainerAppsSandboxBackend()
        entries = {e.name: e for e in await backend.list_dir(str(fake_azure.root))}
        assert entries['dangling'].size is None and not entries['dangling'].is_dir
        assert entries['notdir_link'].size is None and not entries['notdir_link'].is_dir

        sandbox = await backend.get_sandbox()
        real_stat = sandbox.stat_file
        for error, expected in (
            (authentication_error(), WorkspaceUnavailableError),
            (http_error(400, 'lstat /x: permission denied'), PermissionError),
        ):
            calls = 0

            async def fail_symlink(path: str, _err: Exception = error, **kwargs: Any) -> Any:
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise _err
                return await real_stat(path, **kwargs)

            sandbox.stat_file = fail_symlink
            with pytest.raises(expected):
                await backend.list_dir(str(fake_azure.root))
        await backend.aclose()

    async def test_exists_and_remove_errors_are_reported(
        self, fake_azure: FakeAzure, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = AzureContainerAppsSandboxBackend(working_dir=str(fake_azure.root))
        sandbox = await backend.get_sandbox()
        await backend.working_dir()
        (fake_azure.root / 'f').write_bytes(b'x')

        real_exec = sandbox.exec

        async def bad_rm(command: str, **kwargs: Any) -> ExecResult:
            if 'rm -rf' in command:
                return ExecResult(exit_code=1, stdout='', stderr='rm: cannot remove: device busy', execution_time_ms=0)
            return await real_exec(command, **kwargs)  # pragma: no cover

        monkeypatch.setattr(sandbox, 'exec', bad_rm)
        with pytest.raises(WorkspaceError, match='Could not remove'):
            await backend.remove(str(fake_azure.root / 'f'))

        async def bad_exists(command: str, **kwargs: Any) -> ExecResult:
            return ExecResult(exit_code=2, stdout='', stderr='sh: syntax error', execution_time_ms=0)

        monkeypatch.setattr(sandbox, 'exec', bad_exists)
        with pytest.raises(WorkspaceError, match='Could not check whether'):
            await backend.exists('/tmp')
        await backend.aclose()

    async def test_remove_guards_non_ascii_root_and_handles_relative_trailing_slash(
        self, fake_azure: FakeAzure
    ) -> None:
        root = fake_azure.root / 'Équipe'
        backend = AzureContainerAppsSandboxBackend(working_dir=str(root))
        await backend.working_dir()
        # Non-ASCII workspace root must be protected by the guard.
        with pytest.raises(ValueError, match='cannot remove the workspace root'):
            await backend.remove(str(root))

        # Removing a relative directory with a trailing slash deletes the directory itself, not a same-named child.
        nested = root / 'sub' / 'sub'
        nested.mkdir(parents=True)
        await backend.remove('sub/')
        assert not (root / 'sub').exists()
        await backend.aclose()
