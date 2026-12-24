"""MockTransport lets these tests assert request payloads and reproduce transport failures.

A cassette cannot exercise cancellation while the HTTP response stream is closing.
"""

from __future__ import annotations

import base64
import json
import os
import shlex
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

import anyio
import httpx2
import pytest
from pydantic import TypeAdapter

from pydantic_ai import Agent, RunContext
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    LocalWorkspaceBackend,
    Workspace,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import Agent37Sandbox, Agent37SandboxBackend, FileSystem, Shell
from pydantic_ai_harness.agent37_sandbox._runner import RUNNER
from tests.clock_utils import LONG_TIMEOUT, Clock

REF = WorkspaceRef(provider='agent37', id='ab12cd34ef')
CWD = '/home/node/workspace'
JSON_OBJECT = TypeAdapter(dict[str, object])
LAUNCH_ARGS = TypeAdapter(tuple[str, dict[str, str], list[str]])


def exec_result(stdout: str = '', stderr: str = '', exit_code: int = 0, *, truncated: bool = False) -> httpx2.Response:
    return httpx2.Response(
        200, json={'stdout': stdout, 'stderr': stderr, 'exit_code': exit_code, 'truncated': truncated}
    )


class CancellableCloseStream(httpx2.AsyncByteStream):
    """Simulate a response whose first close blocks until the caller is cancelled."""

    def __init__(self) -> None:
        self.closing = anyio.Event()
        self.can_close = anyio.Event()
        self.closed = False

    async def __aiter__(self) -> AsyncGenerator[bytes]:
        yield b'{"id":"ab12cd34ef","deleted":true}'

    async def aclose(self) -> None:
        if not self.closing.is_set():
            self.closing.set()
            await self.can_close.wait()
        self.closed = True


class Agent37Wire:
    """A control and execution plane that records every request and supports ordered exec outcomes."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.exec_responses: list[httpx2.Response | Exception] = []
        self.create_error: httpx2.RequestError | None = None
        self.create_response: httpx2.Response | None = None
        self.get_response: httpx2.Response | None = None
        self.setup_response: httpx2.Response | None = None
        self.delete_response: httpx2.Response | None = None
        self.instance: str | None = None
        self.exec_entered: anyio.Event | None = None

    async def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if request.url.host == 'api.agent37.com':
            assert request.headers['Authorization'] == 'Bearer control-secret'
            assert 'X-Agent37-Key' not in request.headers
            if request.method == 'POST':
                assert request.url.path == '/v1/instances'
                self.instance = REF.id
                if self.create_error is not None:
                    error, self.create_error = self.create_error, None
                    raise error
                if self.create_response is not None:
                    return self.create_response
                return httpx2.Response(201, json={'id': REF.id, 'status': 'running'})
            assert request.url.path == f'/v1/instances/{REF.id}'
            if self.instance is None:
                return httpx2.Response(404, json={'error': {'code': 'not_found'}})
            if request.method == 'DELETE':
                if self.delete_response is not None:
                    return self.delete_response
                self.instance = None
                return httpx2.Response(200, json={'id': REF.id, 'deleted': True})
            assert request.method == 'GET'
            return self.get_response or httpx2.Response(200, json={'id': REF.id, 'status': 'sleeping'})
        assert request.url == f'https://sandbox.agent37.app/v1/instances/{REF.id}/exec'
        assert request.method == 'POST'
        assert request.headers['X-Agent37-Key'] == 'control-secret'
        assert 'Authorization' not in request.headers
        payload = JSON_OBJECT.validate_json(request.content)
        assert isinstance(payload['name'], str) and 1 <= len(payload['name']) <= 128
        command = payload['command']
        assert isinstance(command, str)
        if command.endswith('&& pwd -P'):
            return self.setup_response or exec_result(CWD + '\n')
        if self.exec_entered is not None and self.exec_responses:
            self.exec_entered.set()
            self.exec_entered = None
            await anyio.sleep_forever()
        if self.exec_responses:
            response = self.exec_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        return exec_result('ran remotely\n')

    @asynccontextmanager
    async def client(self) -> AsyncGenerator[httpx2.AsyncClient]:
        # Redirects must stay disabled on the request even if the caller's client enables them.
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle), follow_redirects=True) as client:
            yield client

    def commands(self) -> list[str]:
        return [
            TypeAdapter(str).validate_python(JSON_OBJECT.validate_json(request.content)['command'])
            for request in self.requests
            if request.url.host == 'sandbox.agent37.app'
        ]


class TestAgent37Sandbox:
    @pytest.mark.parametrize(
        'native_asyncio',
        [True, False],
    )
    async def test_lazy_create_attach_and_destroy(self, monkeypatch: pytest.MonkeyPatch, native_asyncio: bool) -> None:
        if not native_asyncio:
            monkeypatch.setattr('pydantic_ai_harness.agent37_sandbox._backend.running_on_asyncio', lambda: False)
        monkeypatch.setenv('AGENT37_API_KEY', 'control-secret')
        wire = Agent37Wire()
        async with wire.client() as client:
            sandbox = Agent37Sandbox(
                http_client=client,
                working_dir=CWD,
                metadata={'owner': 'pax-test'},
                auto_sleep=True,
                idle_timeout_seconds=300,
                auto_delete_seconds=3600,
            )
            backend = sandbox.backend()
            assert backend.ref is None
            assert not wire.requests

            async with anyio.create_task_group() as tasks:
                tasks.start_soon(backend.working_dir)
                tasks.start_soon(backend.working_dir)

            assert backend.ref == REF
            assert [request.method for request in wire.requests] == ['POST', 'POST']
            assert JSON_OBJECT.validate_json(wire.requests[0].content) == {
                'template': 'agent37-base',
                'metadata': {'owner': 'pax-test'},
                'auto_sleep': True,
                'idle_timeout_seconds': 300,
                'auto_delete_seconds': 3600,
            }
            assert wire.commands() == [f'mkdir -p -- {CWD} && cd -- {CWD} && pwd -P']

            attached = sandbox.backend(REF)
            assert attached.ref == REF
            assert await attached.working_dir() == CWD
            assert wire.commands()[-1] == f'cd -- {CWD} && pwd -P'

            await sandbox.destroy(REF)
            await sandbox.destroy(REF)
            with pytest.raises(WorkspaceUnavailableError, match='not found'):
                await sandbox.backend(REF).working_dir()
            assert [request.method for request in wire.requests] == [
                'POST',
                'POST',
                'GET',
                'POST',
                'DELETE',
                'DELETE',
                'GET',
            ]
            assert not client.is_closed

    @pytest.mark.subprocess(
        reason='Exercise the exec supervisor, POSIX quoting and detached Shell job across processes'
    )
    async def test_agent_shell_and_reattachment(self, tmp_path: Path) -> None:
        wire = Agent37Wire()
        local = Workspace(LocalWorkspaceBackend(tmp_path))

        async def serve(request: httpx2.Request) -> httpx2.Response:
            recorded = await wire.handle(request)
            if request.url.host != 'sandbox.agent37.app':
                return recorded
            result = await local.run(wire.commands()[-1], shell=True)
            return exec_result(result.stdout, result.stderr, result.exit_code)

        async with httpx2.AsyncClient(transport=httpx2.MockTransport(serve)) as client:
            capability = Agent37Sandbox(api_key='control-secret', http_client=client, working_dir=str(tmp_path))

            def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
                last = messages[-1]
                assert isinstance(last, ModelRequest)
                for part in last.parts:
                    if isinstance(part, ToolReturnPart):
                        if part.tool_name == 'run_command':
                            return ModelResponse(parts=[ToolCallPart('read_file', {'path': 'project.txt'})])
                        return ModelResponse(parts=[TextPart('done')])
                return ModelResponse(
                    parts=[ToolCallPart('run_command', {'command': 'printf "ran remotely\\n" | tee project.txt'})]
                )

            agent = Agent(FunctionModel(respond), capabilities=[capability, Shell(), FileSystem()])
            first = await agent.run('Print the working directory.')
            second = await agent.run('Print it again.', message_history=first.all_messages())
            assert first.workspace.ref == second.workspace.ref == REF
            returns = [
                (part.tool_name, part.content)
                for m in first.new_messages()
                if isinstance(m, ModelRequest)
                for part in m.parts
                if isinstance(part, ToolReturnPart)
            ]
            assert [name for name, _ in returns] == ['run_command', 'read_file']
            assert all('ran remotely' in str(content) for _, content in returns), returns
            assert [r.method for r in wire.requests if r.url.host == 'api.agent37.com'] == ['POST', 'GET']
            assert wire.instance == REF.id

    async def test_killed_command_checks_for_instance_deletion(self) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [exec_result(exit_code=137) for _ in range(3)]
        async with wire.client() as client:
            sandbox = Agent37Sandbox(api_key='control-secret', http_client=client)
            backend = sandbox.backend()
            assert (await backend.run(['false'])).exit_code == 137
            wire.get_response = httpx2.Response(500)
            assert (await backend.run(['false'])).exit_code == 137
            await sandbox.destroy(REF)
            with pytest.raises(WorkspaceUnavailableError):
                await backend.run(['false'])

    async def test_unused_workspace_makes_no_request(self) -> None:
        wire = Agent37Wire()
        async with wire.client() as client:
            agent = Agent(TestModel(call_tools=[]), capabilities=[Agent37Sandbox(http_client=client)])
            result = await agent.run('No workspace operations.')
            assert result.workspace.ref is None
            assert not wire.requests

    async def test_default_http_client_is_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        wire = Agent37Wire()
        opened: list[httpx2.AsyncClient] = []
        default_client = partial(httpx2.AsyncClient, transport=httpx2.MockTransport(wire.handle))

        def connect() -> httpx2.AsyncClient:
            client = default_client()
            opened.append(client)
            return client

        monkeypatch.setattr(httpx2, 'AsyncClient', connect)
        sandbox = Agent37Sandbox(api_key='control-secret')
        assert await sandbox.backend().working_dir() == CWD
        assert [client.is_closed for client in opened] == [True, True]

    async def test_cancel_during_response_close_releases_stream(self) -> None:
        stream = CancellableCloseStream()
        wire = Agent37Wire()
        wire.instance = REF.id
        wire.delete_response = httpx2.Response(200, stream=stream)
        async with wire.client() as client:
            sandbox = Agent37Sandbox(api_key='control-secret', http_client=client)
            async with anyio.create_task_group() as group:
                group.start_soon(sandbox.destroy, REF)
                await stream.closing.wait()
                group.cancel_scope.cancel()
                stream.can_close.set()
            assert stream.closed
            assert not client.is_closed

    def test_foreign_provider_does_not_select_agent37(self) -> None:
        context = RunContext(deps=None, model=TestModel(), usage=RunUsage())
        assert Agent37Sandbox().get_workspace(context, ref=WorkspaceRef(provider='other', id='foreign')) is None

    async def test_exec_preserves_argv_env_exit_and_streams(self) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [exec_result('out\n', 'err\n', 7)]
        async with wire.client() as client:
            backend = Agent37SandboxBackend(api_key='control-secret', http_client=client)
            argv = ['printf', '%s', 'literal; "$HOME"']
            result = await Workspace(backend).run(argv, env={'VALUE': '- quoted \n value'})
            assert (result.exit_code, result.stdout, result.stderr) == (7, 'out\n', 'err\n')
        assert wire.commands()[0] == 'cd -- "$HOME" && pwd -P'
        command = shlex.split(wire.commands()[1])
        assert command[:3] == ['python3', '-I', '-c']
        assert LAUNCH_ARGS.validate_json(command[5]) == (CWD, {'VALUE': '- quoted \n value'}, argv)

    async def test_binary_round_trip_uses_bounded_requests(self) -> None:
        wire = Agent37Wire()
        path = f'{CWD}/a file'
        binary = bytes(range(256)) * 2300
        encoded = base64.b64encode(binary)
        writes = (len(encoded) + 65535) // 65536
        chunks = [binary[i : i + 65536] for i in range(0, len(binary), 65536)]
        wire.exec_responses = [
            exec_result(f'{len(path)}\n{base64.b64encode(path.encode()).decode()}'),
            *(exec_result() for _ in range(writes + 1)),
            exec_result(f'{len(binary)}\n'),
            *(exec_result(base64.encodebytes(chunk).decode()) for chunk in chunks),
        ]
        async with wire.client() as client:
            workspace = Workspace(Agent37Sandbox(api_key='control-secret', http_client=client).backend())
            await workspace.write_bytes(path, binary)
            assert await workspace.read_bytes(path) == binary
        assert not wire.exec_responses
        commands = wire.commands()
        write_chunks = [
            shlex.split(LAUNCH_ARGS.validate_json(shlex.split(command)[-1])[2][-1])[-3]
            for command in commands[2 : 2 + writes]
        ]
        assert ''.join(write_chunks).encode() == encoded
        assert max(len(request.content) for request in wire.requests) < 1_000_000

    async def test_ambiguous_create_uses_same_key_on_retry(self) -> None:
        wire = Agent37Wire()
        wire.create_error = httpx2.ReadError('lost create response')
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceError, match='control request failed'):
                await backend.working_dir()
            assert backend.ref is None
            assert await backend.working_dir() == CWD
        first, retry, _ = wire.requests
        assert first.headers['Idempotency-Key'] == retry.headers['Idempotency-Key']
        assert first.content == retry.content

    async def test_create_reference_survives_setup_failure(self) -> None:
        wire = Agent37Wire()
        wire.setup_response = exec_result('', 'mkdir: Permission denied', 1)
        async with wire.client() as client:
            sandbox = Agent37Sandbox(api_key='control-secret', http_client=client, working_dir=CWD)
            backend = sandbox.backend()
            with pytest.raises(WorkspaceError, match='working directory'):
                await backend.working_dir()
            assert backend.ref == REF
            wire.setup_response = None
            assert await backend.working_dir() == CWD
            assert [r.method for r in wire.requests if r.url.host == 'api.agent37.com'] == ['POST', 'GET']
            await sandbox.destroy(REF)
            assert wire.instance is None

    @pytest.mark.parametrize('status', ['failed', 'stopping', 'stopped', 'deleting'])
    async def test_unavailable_instance_preserves_ref(self, status: str) -> None:
        wire = Agent37Wire()
        wire.create_response = httpx2.Response(201, json={'id': REF.id, 'status': status})
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceUnavailableError, match=status):
                await backend.working_dir()
            assert backend.ref == REF
            assert not wire.commands()

    @pytest.mark.parametrize(
        ('status', 'ready'),
        [
            ('provisioning', True),
            ('provisioning', False),
            ('starting', True),
            ('restarting', True),
            ('updating', True),
            ('waking', True),
        ],
    )
    async def test_wait_for_instance_readiness(self, monkeypatch: pytest.MonkeyPatch, status: str, ready: bool) -> None:
        wire = Agent37Wire()
        wire.create_response = httpx2.Response(200, json={'id': REF.id, 'status': status})
        clock = Clock()
        clock.install(monkeypatch)

        async def sleep(seconds: float) -> None:
            assert seconds == 1
            if not ready:
                clock.advance(121)
                await anyio.sleep_forever()

        monkeypatch.setattr(anyio, 'sleep', sleep)
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            if ready:
                assert await backend.working_dir() == CWD
                assert [request.method for request in wire.requests] == ['POST', 'GET', 'POST']
            else:
                with pytest.raises(WorkspaceError, match='did not become ready'):
                    await backend.working_dir()
            assert backend.ref == REF

    @pytest.mark.parametrize(
        ('status', 'message'),
        [(401, 'rejected'), (402, 'funded'), (403, 'rejected'), (404, 'not found')],
    )
    async def test_create_errors_do_not_expose_response_text(self, status: int, message: str) -> None:
        wire = Agent37Wire()
        wire.create_response = httpx2.Response(status, text='control-secret')
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceUnavailableError, match=message) as error:
                await backend.working_dir()
        assert 'control-secret' not in str(error.value)
        assert backend.ref is None

    @pytest.mark.parametrize('method', ['POST', 'GET', 'DELETE'])
    @pytest.mark.parametrize(
        ('failure', 'error_type'),
        [
            (httpx2.Response(500, text='control-secret'), WorkspaceError),
            (httpx2.ConnectError('control-secret'), WorkspaceError),
            (httpx2.ReadTimeout('control-secret'), WorkspaceTimeoutError),
        ],
    )
    async def test_control_request_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
        method: str,
        failure: httpx2.Response | httpx2.RequestError,
        error_type: type[WorkspaceError],
    ) -> None:
        wire = Agent37Wire()
        wire.create_response = httpx2.Response(201, json={'id': REF.id, 'status': 'provisioning'})

        async def poll_delay(seconds: float) -> None:
            assert seconds == 1

        async def serve(request: httpx2.Request) -> httpx2.Response:
            if request.method == method:
                wire.requests.append(request)
                if isinstance(failure, httpx2.RequestError):
                    raise failure
                return failure
            return await wire.handle(request)

        monkeypatch.setattr(anyio, 'sleep', poll_delay)
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(serve)) as client:
            sandbox = Agent37Sandbox(api_key='control-secret', http_client=client)
            with pytest.raises(error_type, match='Agent37 control request') as error:
                if method == 'DELETE':
                    await sandbox.destroy(REF)
                else:
                    await sandbox.backend().working_dir()
        assert type(error.value) is error_type
        assert 'control-secret' not in str(error.value)
        assert [request.method for request in wire.requests] == (['POST', 'GET'] if method == 'GET' else [method])

    async def test_invalid_responses_fail_without_fabricating_a_result(self) -> None:
        wire = Agent37Wire()
        wire.create_response = httpx2.Response(201, json={'id': '../other', 'status': 'running'})
        async with wire.client() as client:
            sandbox = Agent37Sandbox(api_key='control-secret', http_client=client)
            backend = sandbox.backend()
            with pytest.raises(WorkspaceError, match='invalid instance response'):
                await backend.working_dir()
            assert backend.ref is None
            wire.create_response = None
            await backend.working_dir()
            wire.get_response = httpx2.Response(200, json={'id': 'other', 'status': 'running'})
            with pytest.raises(WorkspaceError, match='invalid instance response'):
                await sandbox.backend(REF).working_dir()
            wire.exec_responses = [httpx2.Response(200, json={'exit_code': True}), exec_result()]
            with pytest.raises(WorkspaceError, match='invalid command result'):
                await backend.run(['true'])
            wire.delete_response = httpx2.Response(200, json={'id': 'other', 'deleted': True})
            with pytest.raises(WorkspaceError, match='confirm deletion'):
                await sandbox.destroy(REF)
            assert backend.ref == REF
            wire.delete_response = None
            await sandbox.destroy(REF)

    async def test_destroyed_during_command(self) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [httpx2.Response(404, json={'error': 'not_found'})]
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceUnavailableError, match='not found'):
                await backend.run(['true'])
            assert backend.ref == REF
        assert len(wire.commands()) == 2

    @pytest.mark.parametrize('status', [None, 504, 502, 302])
    async def test_ambiguous_exec_never_replays(self, status: int | None) -> None:
        wire = Agent37Wire()
        first = (
            httpx2.ReadTimeout('connection went quiet')
            if status is None
            else httpx2.Response(
                status, headers={'Location': 'https://other.invalid/exec'}, json={'error': 'try_again'}
            )
        )
        wire.exec_responses = [first, exec_result()]
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            expected = WorkspaceTimeoutError if status in (None, 504) else WorkspaceError
            with pytest.raises(expected, match='may still be running'):
                await backend.run(['sleep', '10'])
        setup, launch, stop = wire.commands()
        assert setup.endswith('&& pwd -P')
        assert LAUNCH_ARGS.validate_json(shlex.split(launch)[-1])[2] == ['sleep', '10']
        assert shlex.split(stop) == shlex.split(launch)[:5]

    async def test_provider_truncation_is_not_a_completed_result(self) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [exec_result('part', 'warning', 7, truncated=True)]
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceOutputLimitError, match='truncated') as error:
                await backend.run(['some-command'])
        assert (error.value.stdout, error.value.stderr, error.value.limit) == ('part', 'warning', 512 * 1024)
        assert len(wire.commands()) == 2

    async def test_oversized_exec_response_and_failed_stop(self, caplog: pytest.LogCaptureFixture) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [
            httpx2.Response(200, content=b'x' * (7 * 1024 * 1024)),
            exec_result(stderr='supervisor has not started', exit_code=1),
        ]
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            with pytest.raises(WorkspaceError, match='oversized response'):
                await backend.run(['true'])
        assert 'Could not signal the command supervisor' in caplog.text

    async def test_cancel_sends_distinct_stop_request(self) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [exec_result()]
        entered = anyio.Event()
        wire.exec_entered = entered
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()
            async with anyio.create_task_group() as group:
                group.start_soon(backend.run, ['long-job'])
                await entered.wait()
                group.cancel_scope.cancel()
        _, launch, stop = wire.commands()
        assert shlex.split(stop) == shlex.split(launch)[:5]
        assert backend.ref == REF

    async def test_command_deadline_stops_foreground(self, monkeypatch: pytest.MonkeyPatch) -> None:
        wire = Agent37Wire()
        wire.exec_responses = [exec_result()]
        entered = anyio.Event()
        wire.exec_entered = entered
        clock = Clock()
        clock.install(monkeypatch)
        async with wire.client() as client:
            backend = Agent37Sandbox(api_key='control-secret', http_client=client).backend()

            async def command() -> None:
                with pytest.raises(WorkspaceTimeoutError, match='command timed out'):
                    await backend.run(['long-job'], timeout=LONG_TIMEOUT)

            async with anyio.create_task_group() as group:
                group.start_soon(command)
                await entered.wait()
                clock.advance(LONG_TIMEOUT + 1)
        _, launch, stop = wire.commands()
        assert shlex.split(stop) == shlex.split(launch)[:5]

    async def test_key_and_ref_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv('AGENT37_API_KEY', raising=False)
        capability = Agent37Sandbox()
        with pytest.raises(WorkspaceUnavailableError, match='AGENT37_API_KEY'):
            await capability.backend().working_dir()
        with pytest.raises(ValueError, match='expected'):
            await capability.destroy(WorkspaceRef(provider='e2b', id='foreign'))
        with pytest.raises(ValueError, match='instance ID'):
            capability.backend(WorkspaceRef(provider='agent37', id='../unexpected'))
        with pytest.raises(ValueError, match='exec argument limit'):
            await capability.backend().run(['printf', 'x' * 126000])
        with pytest.raises(ValueError, match='NUL'):
            await capability.backend().run('printf "\x00"', shell=True)
        with pytest.raises(ValueError, match='positive finite'):
            await capability.backend().run(['true'], timeout=0)

    def test_config_validation_and_spec(self) -> None:
        with pytest.raises(UserError, match='absolute POSIX path'):
            Agent37Sandbox(working_dir='relative')
        with pytest.raises(ValueError, match='idle_timeout_seconds'):
            Agent37Sandbox(idle_timeout_seconds=300)
        assert Agent37Sandbox.from_spec(working_dir=CWD, metadata={'owner': True}) == Agent37Sandbox(
            working_dir=CWD, metadata={'owner': True}
        )

    @pytest.mark.parametrize('seconds', [299, 259201])
    def test_reject_idle_timeout_outside_agent37_range(self, seconds: int) -> None:
        with pytest.raises(ValueError, match='idle_timeout_seconds'):
            Agent37Sandbox(auto_sleep=True, idle_timeout_seconds=seconds)

    @pytest.mark.parametrize('seconds', [3599, 31536001])
    def test_reject_auto_delete_outside_agent37_range(self, seconds: int) -> None:
        with pytest.raises(ValueError, match='auto_delete_seconds'):
            Agent37Sandbox(auto_delete_seconds=seconds)

    @pytest.mark.parametrize(('idle_timeout', 'auto_delete'), [(300, 3600), (259200, 31536000)])
    def test_accept_agent37_timeout_boundaries(self, idle_timeout: int, auto_delete: int) -> None:
        Agent37Sandbox(auto_sleep=True, idle_timeout_seconds=idle_timeout, auto_delete_seconds=auto_delete)


@pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')
@pytest.mark.subprocess(reason="Runs the shipped supervisor's stop and launch as the two processes Agent37 runs")
async def test_stop_before_the_supervisor_listens_keeps_the_command_from_starting(tmp_path: Path) -> None:
    """A stop that arrives before the supervisor binds its socket still stops the command: it never starts.

    A command that times out while its interpreter is still starting gets its stop first.
    """
    invocation = uuid4().hex
    stop = await anyio.run_process(['python3', '-I', '-c', RUNNER, invocation])
    assert stop.returncode == 0
    ran = tmp_path / 'ran'
    launch = await anyio.run_process(
        ['python3', '-I', '-c', RUNNER, invocation, json.dumps([str(tmp_path), {}, ['touch', str(ran)]])],
        check=False,
    )
    assert launch.returncode == 137
    assert not ran.exists()
    assert not Path(f'/tmp/.pyai-agent37-{invocation}.stopped').exists()
