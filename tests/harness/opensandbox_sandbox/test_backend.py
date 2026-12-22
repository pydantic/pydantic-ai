"""SDK-boundary tests for `OpenSandboxBackend`, against the fake server.

Each test pins one behavior of OpenSandbox the backend has to handle; the conformance suite covers the protocol.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import os
import signal
import types
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from opensandbox.config import ConnectionConfig
from opensandbox.exceptions import SandboxApiException, SandboxConnectionException, SandboxTimeoutException
from opensandbox.models.sandboxes import PVC, CredentialProxyConfig, NetworkPolicy, NetworkRule, Volume

from pydantic_ai import RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    FileEntry,
    Workspace,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness.opensandbox_sandbox import OpenSandbox, OpenSandboxBackend
from tests._timeouts import READINESS_WAIT_TIMEOUT

from ...conftest import no_leaked_tasks
from . import fake_opensandbox
from .fake_opensandbox import DOMAIN, FakeOpenSandbox, wait_until_gone

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')

_MODULE = 'pydantic_ai_harness.opensandbox_sandbox._backend'


def _create(server: FakeOpenSandbox, working_dir: str, **kwargs: Any) -> OpenSandboxBackend:
    return OpenSandboxBackend(image='fake-image', connection=server.connection, working_dir=working_dir, **kwargs)


@pytest.fixture
def fast_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Advance the backend's clock a second on every read, so its two-second wait for a kill to show ends at once."""
    ticks = itertools.count()
    monkeypatch.setattr(f'{_MODULE}.time', types.SimpleNamespace(monotonic=lambda: float(next(ticks))))
    monkeypatch.setattr(f'{_MODULE}._GONE_POLL_INTERVAL', 0)


async def _wait_for(path: Path) -> None:
    """Wait for a command to create `path`: the signal it reached the point a test acts on."""
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        while not path.exists():
            await anyio.sleep(0.01)


class TestConstruction:
    @pytest.mark.parametrize(
        ('kwargs', 'message'),
        [
            ({}, 'pass exactly one of `image`'),
            ({'image': 'i', 'ref': WorkspaceRef(provider='opensandbox', id='x')}, 'pass exactly one of `image`'),
            ({'ref': WorkspaceRef(provider='docker', id='x')}, "expected 'opensandbox'"),
            ({'image': 'i', 'working_dir': 'relative'}, 'working_dir must be an absolute path'),
            ({'image': 'i', 'sandbox_timeout': 0}, 'sandbox_timeout must be an integer of at least 1'),
            (
                {'image': 'i', 'network_policy': NetworkPolicy(), 'allow_internet_access': False},
                'pass `network_policy` or `allow_internet_access=False`, not both',
            ),
        ],
    )
    def test_invalid_arguments_are_refused(self, kwargs: dict[str, object], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            OpenSandboxBackend(**kwargs)  # pyright: ignore[reportArgumentType]

    def test_building_one_does_no_io(self, server: FakeOpenSandbox) -> None:
        backend = OpenSandboxBackend(image='fake-image', connection=server.connection)
        assert (backend.ref, server.requests) == (None, [])


class TestCommands:
    async def test_stopping_a_command_kills_its_background_children(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """A command outlives its stream and execd signals only its leader, so the backend stops the whole group."""
        backend = _create(server, working_dir)
        pids = Path(working_dir, 'pids')
        script = f'sleep 300 & echo $$ $! > {pids}; wait'
        async with anyio.create_task_group() as group:
            group.start_soon(backend.run, ['sh', '-c', script])
            await _wait_for(pids)
            group.cancel_scope.cancel()
        await wait_until_gone(*map(int, pids.read_text(encoding='utf-8').split()))

    async def test_a_background_child_writing_continuously_does_not_hold_up_the_result(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """execd reports the leader's exit even when a background child keeps writing."""
        with no_leaked_tasks(), anyio.fail_after(READINESS_WAIT_TIMEOUT):
            result = await _create(server, working_dir).run(['sh', '-c', '(while :; do printf x; done) &'])
        assert result.exit_code == 0

    async def test_a_signal_death_reports_128_plus_the_signal(self, server: FakeOpenSandbox, working_dir: str) -> None:
        result = await _create(server, working_dir).run(['sh', '-c', f'kill -{signal.SIGTERM.value} $$'])
        assert result.exit_code == 128 + signal.SIGTERM.value

    async def test_output_past_the_limit_is_refused_and_stopped(
        self, server: FakeOpenSandbox, working_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(f'{_MODULE}._MAX_OUTPUT_BYTES', 1024)
        monkeypatch.setattr(f'{_MODULE}._OUTPUT_PREVIEW_CHARS', 64)
        pid = Path(working_dir, 'pid')
        with pytest.raises(WorkspaceOutputLimitError) as raised:
            await _create(server, working_dir).run(['sh', '-c', f'echo $$ > {pid}; exec yes 0123456789abcdef'])
        assert (raised.value.limit, len(raised.value.stdout)) == (1024, 64)
        await wait_until_gone(int(pid.read_text(encoding='utf-8')))

    async def test_an_execd_older_than_1_1_1_is_refused(self, server: FakeOpenSandbox, working_dir: str) -> None:
        """execd before 1.1.1 drops every line's newline, so no output could be trusted."""
        server.strip_newlines = True
        with pytest.raises(WorkspaceUnavailableError, match=r'execd older than 1\.1\.1'):
            await _create(server, working_dir).run(['true'])

    @pytest.mark.usefixtures('fast_clock')
    async def test_a_command_that_kills_its_wrapper_cannot_run(self, server: FakeOpenSandbox, working_dir: str) -> None:
        """Only a dying sandbox normally kills the wrapper; on a live one the command's result is lost."""
        with pytest.raises(WorkspaceError, match='could not run the command'):
            await _create(server, working_dir).run(['sh', '-c', 'kill -KILL $PPID'])

    @pytest.mark.skipif(
        os.name == 'nt' or getattr(os, 'geteuid', lambda: 1)() == 0,
        reason='root ignores directory permissions, and Windows does not enforce POSIX file modes',
    )
    async def test_a_wrapper_that_cannot_record_its_pid_says_why(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        Path(server.pid_dir).chmod(0o500)
        try:
            with pytest.raises(WorkspaceError, match='must be writable'):
                await _create(server, working_dir).run(['true'])
        finally:
            Path(server.pid_dir).chmod(0o700)

    async def test_env_layers_per_call_over_the_backends(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir, env={'A': 'backend', 'B': 'backend'})
        result = await backend.run(['sh', '-c', 'echo $A $B'], env={'B': 'call'})
        assert result.stdout == 'backend call\n'


class TestNetworkPolicy:
    @pytest.mark.parametrize(
        ('settings', 'expected'),
        [
            ({}, None),
            ({'allow_internet_access': True}, None),
            ({'allow_internet_access': False}, {'defaultAction': 'deny'}),
        ],
        ids=['default', 'enabled', 'disabled'],
    )
    async def test_creation_requests_the_network_policy(
        self, server: FakeOpenSandbox, working_dir: str, settings: dict[str, bool], expected: dict[str, str] | None
    ) -> None:
        await _create(server, working_dir, **settings).working_dir()
        [sandbox] = server.sandboxes.values()
        assert sandbox.network_policy == expected
        assert sandbox.credential_proxy is None
        assert sandbox.volumes is None

    async def test_creation_options_pass_through(self, server: FakeOpenSandbox, working_dir: str) -> None:
        network_policy = NetworkPolicy(
            defaultAction='deny', egress=[NetworkRule(action='allow', target='api.github.com')]
        )
        backend = _create(
            server,
            working_dir,
            network_policy=network_policy,
            credential_proxy=CredentialProxyConfig(enabled=True),
            volumes=[Volume(name='workspace', pvc=PVC(claimName='project-42'), mountPath='/workspace')],
        )
        await backend.working_dir()
        [sandbox] = server.sandboxes.values()
        assert sandbox.network_policy == network_policy.model_dump(by_alias=True, exclude_none=True)
        assert sandbox.credential_proxy == {'enabled': True}
        assert sandbox.volumes == [
            {
                'name': 'workspace',
                'mountPath': '/workspace',
                'pvc': {
                    'claimName': 'project-42',
                    'createIfNotExists': True,
                    'deleteOnSandboxTermination': False,
                    'storageClass': None,
                    'storage': None,
                    'accessModes': None,
                },
                'readOnly': False,
            }
        ]


class TestSecureAccess:
    @pytest.mark.parametrize(
        ('settings', 'expected'),
        [({}, False), ({'secure_access': False}, False), ({'secure_access': True}, True)],
        ids=['default', 'disabled', 'enabled'],
    )
    async def test_creation_requests_secure_access(
        self, server: FakeOpenSandbox, working_dir: str, settings: dict[str, bool], expected: bool
    ) -> None:
        await _create(server, working_dir, **settings).working_dir()
        [sandbox] = server.sandboxes.values()
        assert sandbox.secure_access is expected

    @pytest.mark.parametrize('attach', [False, True], ids=['create', 'attach'])
    async def test_the_sdk_authenticates_secured_command_endpoints(
        self, server: FakeOpenSandbox, working_dir: str, attach: bool
    ) -> None:
        created = _create(server, working_dir, secure_access=True)
        await created.working_dir()
        backend = created
        if attach:
            assert created.ref is not None
            backend = OpenSandboxBackend(ref=created.ref, connection=server.connection, working_dir=working_dir)
        assert (await backend.run(['echo', 'authenticated'])).stdout == 'authenticated\n'

    @pytest.mark.parametrize('token', [None, 'wrong'], ids=['missing-token', 'wrong-token'])
    async def test_missing_or_wrong_endpoint_tokens_are_rejected(
        self, server: FakeOpenSandbox, working_dir: str, token: str | None
    ) -> None:
        backend = _create(server, working_dir, secure_access=True)
        await backend.working_dir()
        assert backend.ref is not None
        headers = {'open-sandbox-api-key': fake_opensandbox.API_KEY}
        if token is not None:
            headers['OpenSandbox-Secure-Access'] = token
        async with httpx.AsyncClient(transport=server, headers=headers) as client:
            response = await client.get(
                f'http://execd.{DOMAIN}/{backend.ref.id}/proxy/{fake_opensandbox.EXECD_PORT}/ping'
            )
        assert response.status_code == 401


class TestLifecycle:
    async def test_the_sandbox_is_tagged_and_sized_as_asked(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir, resource={'cpu': '500m', 'memory': '1Gi'})
        await backend.run(['true'])
        assert backend.ref is not None
        sandbox = server.sandboxes[backend.ref.id]
        assert sandbox.resource == {'cpu': '500m', 'memory': '1Gi'}
        assert list(sandbox.metadata) == ['pydantic-ai-create']

    async def test_a_server_without_an_api_key_works(self, server: FakeOpenSandbox, working_dir: str) -> None:
        """A local server may run without authentication; the backend must not need a key."""
        server.api_key = None
        connection = ConnectionConfig(domain=DOMAIN, transport=server)
        backend = OpenSandboxBackend(image='fake-image', connection=connection, working_dir=working_dir)
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'

    async def test_a_rejected_api_key_is_unavailable_without_echoing_it(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        connection = ConnectionConfig(domain=DOMAIN, api_key='secret-wrong-key', transport=server)
        backend = OpenSandboxBackend(image='fake-image', connection=connection, working_dir=working_dir)
        with pytest.raises(WorkspaceUnavailableError, match=r'rejected the API key \(INVALID_API_KEY\)') as raised:
            await backend.run(['true'])
        assert 'secret-wrong-key' not in str(raised.value)

    async def test_a_create_the_server_rejects_as_invalid_is_unavailable(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """Such as an invalid `resource`; the server made no sandbox, so none is looked up."""
        server.refuse = (400, 'SANDBOX::INVALID_PARAMETER')
        backend = _create(server, working_dir, resource={'cpu': 'lots'})
        with pytest.raises(WorkspaceUnavailableError, match='Could not create an OpenSandbox sandbox'):
            await backend.run(['true'])
        assert server.requests == ['POST /v1/sandboxes']

    async def test_a_server_failure_on_create_stays_transient(self, server: FakeOpenSandbox, working_dir: str) -> None:
        """A 5xx, such as an image the server could not pull, propagates for a durable engine to retry."""
        server.refuse = (500, 'DOCKER::SANDBOX_IMAGE_PULL_FAILED')
        backend = _create(server, working_dir)
        with pytest.raises(SandboxApiException):
            await backend.run(['true'])
        assert backend.ref is None

    async def test_a_lost_create_response_still_records_the_sandbox(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """On Kubernetes the server answers a create once the pod runs, which can outlast the SDK's request timeout."""
        server.lose_create_response = True
        backend = _create(server, working_dir)
        with pytest.raises(SandboxTimeoutException):
            await backend.run(['true'])
        assert backend.ref is not None
        sandbox = server.sandboxes[backend.ref.id]
        # Once the sandbox runs, the next operation attaches to it instead of creating another.
        sandbox.state = 'Running'
        server.lose_create_response = False
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'
        assert list(server.sandboxes) == [sandbox.id]

    async def test_a_create_cancelled_by_a_cancel_scope_still_records_the_sandbox(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        backend = _create(server, working_dir)
        with anyio.CancelScope() as scope:
            server.during_create = scope.cancel
            await backend.run(['true'])
        assert scope.cancelled_caught
        assert backend.ref is not None and list(server.sandboxes) == [backend.ref.id]

    async def test_a_create_cancelled_by_task_cancel_still_records_the_sandbox(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """A native `Task.cancel()`, as Temporal sends, gets through a same-task shield; the record must not."""
        backend = _create(server, working_dir)
        task = asyncio.ensure_future(backend.run(['true']))
        server.during_create = task.cancel
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend.ref is not None and list(server.sandboxes) == [backend.ref.id]

    async def test_a_create_cancelled_by_task_cancel_whose_response_is_lost_still_records_the_sandbox(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """The cancellation is raised instead of the create's error, so the lookup cannot wait for that error."""
        server.lose_create_response = True
        backend = _create(server, working_dir)
        task = asyncio.ensure_future(backend.run(['true']))
        server.during_create = task.cancel
        with pytest.raises(asyncio.CancelledError):
            await task
        assert backend.ref is not None and list(server.sandboxes) == [backend.ref.id]

    async def test_attaching_to_a_sandbox_being_deleted_is_unavailable(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """A killed sandbox still answers for a few seconds on Kubernetes, reporting `Stopping`."""
        created = _create(server, working_dir)
        await created.run(['true'])
        assert created.ref is not None
        server.stopping = True
        await server.kill(created.ref.id)
        attached = OpenSandboxBackend(ref=created.ref, connection=server.connection, working_dir=working_dir)
        with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
            await attached.run(['true'])

    async def test_a_kill_during_a_command_waits_for_the_server_to_catch_up(
        self, server: FakeOpenSandbox, working_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The broken stream precedes the control plane changing from `Running` to `Stopping`."""
        monkeypatch.setattr(f'{_MODULE}._GONE_POLL_INTERVAL', 0)
        backend = _create(server, working_dir)
        started = Path(working_dir, 'started')

        async def run_until_killed() -> None:
            with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
                await backend.run(['sh', '-c', f'touch {started}; exec sleep 300'])

        async with anyio.create_task_group() as group:
            group.start_soon(run_until_killed)
            await _wait_for(started)
            assert backend.ref is not None
            server.stopping = True
            server.stale_running_queries = 1
            await server.kill(backend.ref.id)
        assert backend.ref is not None
        assert server.requests.count(f'GET /v1/sandboxes/{backend.ref.id}') == 2

    async def test_a_sandbox_the_sdk_killed_after_a_failed_create_is_not_recorded(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """The SDK kills a sandbox whose create failed after the server answered; recording it would turn a
        transient failure into a backend that can only report the sandbox gone."""
        server.endpoint_error = (500, 'DOCKER::SANDBOX_QUERY_FAILED')
        server.stopping = True
        backend = _create(server, working_dir)
        with pytest.raises(SandboxApiException):
            await backend.run(['true'])
        assert backend.ref is None
        server.endpoint_error = None
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'


class TestWorkingDir:
    async def test_none_uses_the_images_own(self, server: FakeOpenSandbox, working_dir: str) -> None:
        server.image_working_dir = working_dir
        backend = OpenSandboxBackend(image='fake-image', connection=server.connection, working_dir=None)
        assert await backend.working_dir() == str(Path(working_dir).resolve())

    async def test_one_that_cannot_be_created_is_an_error_until_it_can(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """The sandbox stays, and the next call tries the working directory again."""
        Path(working_dir, 'file').touch()
        backend = _create(server, f'{working_dir}/file/sub')
        with pytest.raises(WorkspaceError, match='Could not create or enter the working directory'):
            await backend.run(['true'])
        ref = backend.ref
        Path(working_dir, 'file').unlink()
        assert (await backend.run(['pwd'])).stdout == f'{Path(working_dir, "file", "sub").resolve()}\n'
        assert backend.ref == ref

    async def test_one_a_command_deleted_fails_later_commands_but_not_the_sandbox(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """execd refuses a missing working directory; the sandbox is fine, so the error is the command's.

        Only a broken stream waits for the server to catch up with a kill: this asks for the sandbox's state once.
        """
        backend = _create(server, f'{working_dir}/project')
        await backend.run(['rm', '-r', f'{working_dir}/project'])
        assert backend.ref is not None
        state = f'GET /v1/sandboxes/{backend.ref.id}'
        asked = server.requests.count(state)
        with pytest.raises(WorkspaceError, match='working directory does not exist') as raised:
            await backend.run(['true'])
        assert not isinstance(raised.value, WorkspaceUnavailableError)
        assert server.requests.count(state) == asked + 1
        Path(working_dir, 'project').mkdir()
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'


class TestServerErrors:
    """A refused request is the caller's; anything else the server says propagates for a durable engine to retry."""

    async def test_attaching_with_a_rejected_key_is_unavailable(self, server: FakeOpenSandbox) -> None:
        connection = ConnectionConfig(domain=DOMAIN, api_key='wrong', transport=server)
        backend = OpenSandboxBackend(ref=WorkspaceRef(provider='opensandbox', id='x'), connection=connection)
        with pytest.raises(WorkspaceUnavailableError, match='rejected the API key'):
            await backend.run(['true'])

    async def test_a_server_failure_on_attach_destroy_or_command_propagates(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        backend = _create(server, working_dir)
        await backend.run(['true'])
        assert backend.ref is not None
        server.refuse = (503, 'UNAVAILABLE')
        with pytest.raises(SandboxApiException):
            await backend.run(['true'])
        attached = OpenSandboxBackend(ref=backend.ref, connection=server.connection, working_dir=working_dir)
        with pytest.raises(SandboxApiException):
            await attached.run(['true'])
        with pytest.raises(SandboxApiException):
            await OpenSandbox[None](connection=server.connection).destroy(backend.ref)

    @pytest.mark.usefixtures('fast_clock')
    async def test_a_broken_stream_on_a_running_sandbox_stays_transient(
        self, server: FakeOpenSandbox, working_dir: str
    ) -> None:
        """The backend waits its two seconds for a kill to show, then lets the failure propagate."""
        backend = _create(server, working_dir)
        started = Path(working_dir, 'started')

        async def run_until_broken() -> None:
            with pytest.raises(SandboxConnectionException):
                await backend.run(['sh', '-c', f'touch {started}; exec sleep 300'])

        async with anyio.create_task_group() as group:
            group.start_soon(run_until_broken)
            await _wait_for(started)
            assert backend.ref is not None
            server.break_streams(backend.ref.id)

    async def test_a_broken_stream_from_an_unreachable_server_propagates_at_once(
        self, server: FakeOpenSandbox, working_dir: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Waiting for a killed sandbox to settle would now outlast the limit, which no stall reaches.
        monkeypatch.setattr(f'{_MODULE}._GONE_SETTLE', 3600.0)
        backend = _create(server, working_dir)
        started = Path(working_dir, 'started')

        async def run_until_broken() -> None:
            with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(SandboxConnectionException):
                await backend.run(['sh', '-c', f'touch {started}; exec sleep 3000'])

        async with anyio.create_task_group() as group:
            group.start_soon(run_until_broken)
            await _wait_for(started)
            assert backend.ref is not None
            server.unreachable = True
            server.break_streams(backend.ref.id)

    async def test_a_lost_create_whose_lookup_fails_keeps_the_original_error(
        self, server: FakeOpenSandbox, working_dir: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        server.lose_create_response = True
        server.during_create = lambda: setattr(server, 'unreachable', True)
        backend = _create(server, working_dir)
        with caplog.at_level(logging.WARNING), pytest.raises(SandboxTimeoutException):
            await backend.run(['true'])
        assert backend.ref is None
        assert 'Could not look up the OpenSandbox sandbox' in caplog.text


class TestSandboxTimeout:
    async def test_none_means_no_expiry_and_no_renewal(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir)
        await backend.run(['true'])
        await backend.run(['true'])
        assert backend.ref is not None
        assert (server.sandboxes[backend.ref.id].expires_at, server.renewals) == (None, [])

    async def test_attaching_renews_it(self, server: FakeOpenSandbox, working_dir: str) -> None:
        created = _create(server, working_dir, sandbox_timeout=600)
        await created.run(['true'])
        assert created.ref is not None
        attached = OpenSandboxBackend(
            ref=created.ref, connection=server.connection, working_dir=working_dir, sandbox_timeout=600
        )
        before = datetime.now(UTC) + timedelta(seconds=600)
        await attached.run(['true'])
        [(sandbox_id, expires_at)] = server.renewals
        assert sandbox_id == created.ref.id
        assert before <= datetime.fromisoformat(expires_at) <= datetime.now(UTC) + timedelta(seconds=600)

    async def test_every_operation_after_the_create_renews_it(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir, sandbox_timeout=600)
        await backend.run(['true'])
        assert server.renewals == []
        before = datetime.now(UTC) + timedelta(seconds=600)
        await backend.run(['true'])
        await backend.run(['true'])
        assert backend.ref is not None
        assert [sandbox_id for sandbox_id, _ in server.renewals] == [backend.ref.id] * 2
        after = datetime.now(UTC) + timedelta(seconds=600)
        assert all(before <= datetime.fromisoformat(expires_at) <= after for _, expires_at in server.renewals)

    async def test_one_that_ran_out_is_unavailable(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir, sandbox_timeout=600)
        await backend.run(['true'])
        assert backend.ref is not None
        await server.kill(backend.ref.id)
        with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
            await backend.run(['true'])

    async def test_a_server_failure_on_renewal_stays_transient(self, server: FakeOpenSandbox, working_dir: str) -> None:
        backend = _create(server, working_dir, sandbox_timeout=600)
        await backend.run(['true'])
        server.refuse = (503, 'UNAVAILABLE')
        with pytest.raises(SandboxApiException):
            await backend.run(['true'])
        server.refuse = None
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'


class TestServerScheme:
    @pytest.mark.parametrize(
        ('domain', 'scheme'),
        [
            pytest.param(f'https://{DOMAIN}', 'https', id='https'),
            pytest.param(f'http://{DOMAIN}', 'http', id='http'),
            pytest.param(DOMAIN, 'http', id='no-scheme'),
        ],
    )
    async def test_the_environment_domain_scheme_covers_command_requests(
        self, server: FakeOpenSandbox, monkeypatch: pytest.MonkeyPatch, working_dir: str, domain: str, scheme: str
    ) -> None:
        """The SDK applies the domain's scheme to the management API only, and sends command and file requests
        with `ConnectionConfig.protocol`; without a `connection`, an `https://` domain must reach both."""
        schemes: set[str] = set()

        class Recording(fake_opensandbox.OwnedTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                schemes.add(request.url.scheme)
                return await super().handle_async_request(request)

        def transport(**_: object) -> Recording:
            return Recording(server)

        monkeypatch.setattr(httpx, 'AsyncHTTPTransport', transport)
        monkeypatch.setenv('OPEN_SANDBOX_DOMAIN', domain)
        monkeypatch.setenv('OPEN_SANDBOX_API_KEY', fake_opensandbox.API_KEY)
        backend = OpenSandboxBackend(image='fake-image', working_dir=working_dir)
        assert (await backend.run(['echo', 'ok'])).stdout == 'ok\n'
        await backend.aclose()
        assert any(request.endswith('/command') for request in server.requests)
        assert schemes == {scheme}


class TestTransport:
    async def test_get_sandbox_returns_a_handle_that_stays_open(
        self, server: FakeOpenSandbox, owned_connection: ConnectionConfig, working_dir: str
    ) -> None:
        """Even from a backend that closes after each operation, as Temporal's are, the handle stays usable."""
        capability = OpenSandbox[None](image='fake-image', connection=owned_connection, working_dir=working_dir)
        backend = capability.get_workspace(RunContext(deps=None, model=TestModel(), usage=RunUsage()), ref=None)
        assert isinstance(backend, OpenSandboxBackend)
        sandbox = await backend.get_sandbox()
        assert (await sandbox.commands.run('echo open')).logs.stdout[0].text == 'open\n'
        await backend.aclose()

    async def test_closing_before_any_operation_does_nothing(self, server: FakeOpenSandbox) -> None:
        await OpenSandboxBackend(image='fake-image', connection=server.connection).aclose()
        assert server.requests == []

    async def test_closing_closes_the_transport_and_the_next_operation_attaches_again(
        self, server: FakeOpenSandbox, owned_connection: ConnectionConfig, working_dir: str
    ) -> None:
        backend = OpenSandboxBackend(image='fake-image', connection=owned_connection, working_dir=working_dir)
        await backend.run(['true'])
        await backend.aclose()
        assert server.closed_transports == server.opened_transports > 0
        server.requests.clear()
        assert (await backend.run(['echo', 'again'])).stdout == 'again\n'
        assert any(request.endswith('/endpoints/44772') for request in server.requests)
        assert 'POST /v1/sandboxes' not in server.requests
        await backend.aclose()
        assert server.closed_transports == server.opened_transports

    async def test_closing_as_an_operation_starts_keeps_its_transport_open(
        self, server: FakeOpenSandbox, owned_connection: ConnectionConfig, working_dir: str
    ) -> None:
        backend = OpenSandboxBackend(image='fake-image', connection=owned_connection, working_dir=working_dir)
        await backend.run(['true'])
        closed = server.closed_transports
        started, release = Path(working_dir, 'started'), Path(working_dir, 'release')
        script = f'touch {started}; while [ ! -e {release} ]; do sleep 0.01; done'
        closing = asyncio.create_task(backend.aclose())
        running = asyncio.create_task(backend.run(['sh', '-c', script]))
        try:
            await _wait_for(started)
            await closing
            assert server.closed_transports == closed
        finally:
            release.touch()
            await running
            await backend.aclose()

    async def test_closing_during_an_operation_waits_for_it(
        self, server: FakeOpenSandbox, owned_connection: ConnectionConfig, working_dir: str
    ) -> None:
        backend = OpenSandboxBackend(image='fake-image', connection=owned_connection, working_dir=working_dir)
        started, release = Path(working_dir, 'started'), Path(working_dir, 'release')
        script = f'touch {started}; while [ ! -e {release} ]; do sleep 0.01; done'
        async with anyio.create_task_group() as group:
            group.start_soon(backend.run, ['sh', '-c', script])
            await _wait_for(started)
            await backend.aclose()
            assert server.closed_transports < server.opened_transports
            release.touch()
        assert server.closed_transports == server.opened_transports

    async def test_a_close_deferred_by_an_operation_applies_once(
        self, server: FakeOpenSandbox, owned_connection: ConnectionConfig, working_dir: str
    ) -> None:
        """Not a VCR test: the deferral depends on an operation in flight, which the fake server holds open."""
        backend = OpenSandboxBackend(image='fake-image', connection=owned_connection, working_dir=working_dir)
        started, release = Path(working_dir, 'started'), Path(working_dir, 'release')
        script = f'touch {started}; while [ ! -e {release} ]; do sleep 0.01; done'
        async with anyio.create_task_group() as group:
            group.start_soon(backend.run, ['sh', '-c', script])
            await _wait_for(started)
            await backend.aclose()
            release.touch()
        assert server.closed_transports == server.opened_transports
        assert backend.ref is not None
        server.requests.clear()
        await backend.run(['true'])
        await backend.run(['true'])
        assert server.requests.count(f'GET /v1/sandboxes/{backend.ref.id}') == 1
        assert server.opened_transports == server.closed_transports + 1
        await backend.aclose()


class TestDestroy:
    async def test_destroying_a_missing_sandbox_returns_quietly(self, server: FakeOpenSandbox) -> None:
        await OpenSandbox[None](connection=server.connection).destroy(
            WorkspaceRef(provider='opensandbox', id=str(uuid.uuid4()))
        )

    async def test_destroying_with_a_rejected_key_is_unavailable(self, server: FakeOpenSandbox) -> None:
        connection = ConnectionConfig(domain=DOMAIN, api_key='wrong', transport=server)
        with pytest.raises(WorkspaceUnavailableError, match='rejected the API key'):
            await OpenSandbox[None](connection=connection).destroy(
                WorkspaceRef(provider='opensandbox', id=str(uuid.uuid4()))
            )


@pytest.mark.parametrize('anyio_backend', ['trio'])
async def test_trio_is_refused_before_any_request(server: FakeOpenSandbox, working_dir: str) -> None:
    """The SDK runs its calls on asyncio tasks, so Trio gets a clear `UserError` instead; closing has nothing to do."""
    backend = _create(server, working_dir)
    await backend.aclose()
    with pytest.raises(UserError, match='OpenSandbox needs the asyncio event loop'):
        await backend.run(['true'])
    with pytest.raises(UserError, match='OpenSandbox needs the asyncio event loop'):
        await OpenSandbox[None](connection=server.connection).destroy(WorkspaceRef(provider='opensandbox', id='x'))
    assert server.requests == []


async def test_workspace_binary_round_trip_uses_native_files(server: FakeOpenSandbox, working_dir: str) -> None:
    """A binary round trip uses execd's file API instead of shell transfers."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    payload = bytes(range(256)) * 300
    await workspace.write_bytes('blob.bin', payload)
    assert await workspace.read_bytes('blob.bin') == payload
    assert any('/files/upload' in request for request in server.requests)
    assert any('/files/download' in request for request in server.requests)
    await backend.aclose()


async def test_workspace_filesystem_contract_preserves_symlinks_and_errors(
    server: FakeOpenSandbox, working_dir: str
) -> None:
    """Workspace file operations keep local semantics through execd's file API."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await workspace.write_bytes('new.bin', b'x')
    await backend.run(['chmod', '600', 'new.bin'])
    await workspace.write_bytes('new.bin', b'y')
    assert await workspace.read_bytes('new.bin') == b'y'
    result = await backend.run(['stat', '-c', '%a', 'new.bin'])
    assert result.stdout.strip() == '600'

    await workspace.write_bytes('target.bin', b'old')
    await backend.run(['ln', '-s', 'target.bin', 'link.bin'])
    await workspace.write_bytes('link.bin', b'new')
    assert await workspace.read_bytes('target.bin') == b'new'
    await workspace.remove('link.bin')
    assert await workspace.read_bytes('target.bin') == b'new'
    assert not await workspace.exists('link.bin')

    await workspace.make_dir('sub')
    await backend.run(['ln', '-s', 'sub', 'sublink'])
    assert [entry.name for entry in await workspace.list_dir('sublink')] == []

    await backend.run(['mkfifo', 'pipe'])
    with pytest.raises(OSError, match='not a regular file'):
        await workspace.write_bytes('pipe', b'x')
    with pytest.raises(OSError, match='not a regular file'):
        await workspace.read_bytes('pipe')

    with pytest.raises(FileNotFoundError):
        await workspace.read_bytes('missing.bin')
    with pytest.raises(IsADirectoryError):
        await workspace.read_bytes(working_dir)
    with pytest.raises(FileNotFoundError):
        await workspace.remove('missing.bin')
    with pytest.raises(ValueError, match='ancestor'):
        await workspace.remove(working_dir)
    await backend.aclose()


async def test_workspace_rewrite_keeps_a_zero_mode(server: FakeOpenSandbox, working_dir: str) -> None:
    """A mode-000 file is rewritten with mode `0`, which execd leaves alone, not the new-file `644`."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await workspace.write_bytes('locked.bin', b'x')
    await backend.run(['chmod', '000', 'locked.bin'])
    # Only root may open a mode-000 file; either way the upload must not widen its mode.
    with contextlib.suppress(PermissionError):
        await workspace.write_bytes('locked.bin', b'y')
    assert server.upload_modes[-1] == 0
    assert (await backend.run(['stat', '-c', '%a', 'locked.bin'])).stdout.strip() == '0'
    await backend.aclose()


async def test_workspace_lists_a_broken_symlink_without_a_size(server: FakeOpenSandbox, working_dir: str) -> None:
    """A broken child link is a file of unknown size, not one the length of its target text."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await workspace.make_dir('dir')
    await backend.run(['ln', '-s', 'nowhere-at-all', 'dir/broken'])
    assert await workspace.list_dir('dir') == [
        FileEntry(name='broken', path=f'{working_dir}/dir/broken', is_dir=False, size=None)
    ]
    await backend.aclose()


async def test_workspace_paths_with_a_dollar_go_through_the_shell(server: FakeOpenSandbox, working_dir: str) -> None:
    """execd expands `$NAME` in a path, so a path holding `$` never reaches its file API."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await backend.run(['true'])
    server.requests.clear()
    await workspace.make_dir('$HOME')
    await workspace.write_bytes('$HOME/a.txt', b'literal')
    assert await workspace.read_bytes('$HOME/a.txt') == b'literal'
    assert (await workspace.stat('$HOME/a.txt')).size == 7
    assert [entry.name for entry in await workspace.list_dir('$HOME')] == ['a.txt']
    assert await workspace.exists('$HOME/a.txt')
    await workspace.remove('$HOME')
    assert not await workspace.exists('$HOME')
    assert not [request for request in server.requests if '/files' in request or '/directories' in request]
    assert not Path(working_dir, '$HOME').exists()
    await backend.aclose()


async def test_a_rejected_key_on_a_file_operation_stays_redacted(server: FakeOpenSandbox, working_dir: str) -> None:
    """A 403 whose message says "permission denied" is still an authentication failure, not a file error."""
    backend = _create(server, working_dir)
    await backend.run(['true'])
    server.refuse = (403, 'permission denied')
    with pytest.raises(WorkspaceUnavailableError, match='rejected the API key') as raised:
        await Workspace(backend).read_bytes('a.txt')
    assert 'refused' not in str(raised.value)
    server.refuse = None
    await backend.aclose()


async def test_workspace_removes_a_symlink_itself_through_the_shell(server: FakeOpenSandbox, working_dir: str) -> None:
    """execd's file delete follows a link, so links to a directory and broken links are removed with `rm`."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await workspace.make_dir('dir')
    await backend.run(['ln', '-s', 'dir', 'dirlink'])
    await backend.run(['ln', '-s', 'nowhere-at-all', 'broken'])
    await workspace.remove('dirlink')
    await workspace.remove('broken')
    assert sorted(os.listdir(working_dir)) == ['dir']
    await backend.aclose()


async def test_workspace_path_under_a_file_is_not_a_directory(server: FakeOpenSandbox, working_dir: str) -> None:
    """execd reports a path under a file as a 500, which is the builtin `NotADirectoryError`."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await workspace.write_bytes('file.txt', b'x')
    assert not await workspace.exists('file.txt/sub')
    with pytest.raises(NotADirectoryError, match='not a directory'):
        await workspace.read_bytes('file.txt/sub')
    await backend.aclose()


async def test_workspace_file_operation_on_a_killed_sandbox_is_unavailable(
    server: FakeOpenSandbox, working_dir: str
) -> None:
    """A file request to a sandbox that is gone fails to connect, which is the sandbox's unavailability."""
    backend = _create(server, working_dir)
    await backend.run(['true'])
    assert backend.ref is not None
    await server.kill(backend.ref.id)
    with pytest.raises(WorkspaceUnavailableError, match='no longer exists'):
        await Workspace(backend).read_bytes('a.txt')
    await backend.aclose()


async def test_workspace_file_server_failure_propagates(server: FakeOpenSandbox, working_dir: str) -> None:
    """A 500 that names no path error is the server's, left for a durable engine to retry."""
    backend = _create(server, working_dir)
    await backend.run(['true'])
    server.refuse = (500, 'RUNTIME_ERROR')
    with pytest.raises(SandboxApiException, match='RUNTIME_ERROR'):
        await Workspace(backend).read_bytes('a.txt')
    server.refuse = None
    await backend.aclose()


async def test_workspace_new_files_and_directories_follow_the_umask(server: FakeOpenSandbox, working_dir: str) -> None:
    """A new file is `666` and a new directory `777` under the sandbox's umask, as the shell creates them."""
    backend = _create(server, working_dir)
    workspace = Workspace(backend)
    await backend.run(['true'])
    previous = os.umask(0o077)
    try:
        await workspace.write_bytes('new/file.txt', b'x')
        await workspace.write_bytes('new/other.txt', b'y')
        await workspace.make_dir('made')
    finally:
        os.umask(previous)
    modes = await backend.run(['stat', '-c', '%a', 'new', 'new/file.txt', 'new/other.txt', 'made'])
    assert modes.stdout.split() == ['700', '600', '600', '700']
    # The umask is asked for once.
    assert server.upload_modes == [600, 600]
    await backend.aclose()
