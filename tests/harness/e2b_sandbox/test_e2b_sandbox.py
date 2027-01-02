"""Public E2B workspace capability tests."""

from __future__ import annotations

import asyncio
import gc
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import anyio
import pytest
from e2b import SandboxNetworkOpts
from e2b.exceptions import AuthenticationException, RateLimitException, SandboxException
from inline_snapshot import snapshot

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    ReadOnlyWorkspace,
    Workspace,
    WorkspaceAccessError,
    WorkspaceBackend,
    WorkspaceError,
    WorkspaceGoneError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import SandboxProvider, SupportsSandboxSleep, SupportsSandboxStatus
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.e2b_sandbox import E2BSandbox, E2BSandboxBackend
from tests.conftest import Instrumented

from .._tool_calls import call_tools
from .fake_e2b import FakeE2B

posix_only = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')


def test_env_is_not_shown_in_repr() -> None:
    secret = 'sensitive-credential-value'
    capability = E2BSandbox(env={'TOKEN': secret})
    assert secret not in repr(capability)
    assert secret not in str(capability)
    assert secret not in repr(E2BSandboxBackend(env={'TOKEN': secret}))


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.E2BSandbox is E2BSandbox
    assert pydantic_ai_harness.E2BSandboxBackend is E2BSandboxBackend
    assert {'E2BSandbox', 'E2BSandboxBackend'} <= set(pydantic_ai_harness.__all__)


async def test_destroy_ref_without_attaching(fake_e2b: FakeE2B) -> None:
    provider = E2BSandbox()
    fake_e2b.new_sandbox('sbx-keep')
    backend = provider.backend(WorkspaceRef(provider='e2b', id='sbx-keep'))
    assert isinstance(backend, E2BSandboxBackend)
    assert backend.ref is not None
    await provider.destroy(backend.ref)
    assert fake_e2b.sandboxes[0].killed
    assert not fake_e2b.connect_calls


async def test_destroy_is_idempotent_and_maps_rejected_credentials(fake_e2b: FakeE2B) -> None:
    provider = E2BSandbox()
    fake_e2b.new_sandbox('sbx-gone')
    ref = WorkspaceRef(provider='e2b', id='sbx-gone')
    await provider.destroy(ref)
    await provider.destroy(ref)
    await provider.destroy(WorkspaceRef(provider='e2b', id='never-existed'))
    fake_e2b.kill_error = AuthenticationException('invalid API key sensitive-credential-value')
    with pytest.raises(WorkspaceUnavailableError) as exc:
        await provider.destroy(ref)
    assert str(exc.value) == (
        'Credentials rejected. E2B rejected the credentials. Set a valid E2B_API_KEY in the environment, or pass a configured `e2b.E2B` as `client=`.'
    )
    fake_e2b.kill_error = AuthenticationException('API key is required, please visit the API Keys tab')
    with pytest.raises(WorkspaceUnavailableError, match=r'^No E2B API key found\. Set E2B_API_KEY'):
        await provider.destroy(ref)


async def test_client_reaches_create_attach_and_destroy(fake_e2b: FakeE2B) -> None:
    capability = E2BSandbox(client=fake_e2b.client('a'))
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    new = capability.get_workspace(ctx, ref=None)
    assert isinstance(new, E2BSandboxBackend)
    await new.get_sandbox()

    ref = WorkspaceRef(provider='e2b', id='sbx-1')
    for backend in (capability.get_workspace(ctx, ref=ref), capability.backend(ref)):
        assert isinstance(backend, E2BSandboxBackend)
        await backend.get_sandbox()
    await capability.destroy(ref)
    assert fake_e2b.clients == ['a', 'a', 'a', 'a']


async def test_no_client_leaves_it_to_the_environment(fake_e2b: FakeE2B) -> None:
    capability = E2BSandbox()
    await E2BSandboxBackend().get_sandbox()
    ref = WorkspaceRef(provider='e2b', id='sbx-1')
    await capability.backend(ref).get_sandbox()
    await capability.destroy(ref)
    assert fake_e2b.clients == [None, None, None]


async def test_a_capability_can_use_each_users_client_from_deps(fake_e2b: FakeE2B) -> None:
    @dataclass
    class EachUsersClient(AbstractCapability[str]):
        def get_workspace(self, ctx: RunContext[str], *, ref: WorkspaceRef | None) -> WorkspaceBackend | None:
            return E2BSandboxBackend(client=fake_e2b.client(ctx.deps), ref=ref)

    agent = Agent(TestModel(call_tools=['run_command']), deps_type=str, capabilities=[EachUsersClient()])

    @agent.tool
    async def run_command(ctx: RunContext[str]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    await agent.run('run', deps='a')
    await agent.run('run', deps='b')
    assert fake_e2b.clients == ['a', 'b']


def test_agent_spec_schema_publishes_every_field_but_the_client_and_network_options() -> None:
    """`from_spec` lists its fields by hand, so each new field must be added there too.

    `network_options` is code-only.
    """
    definitions = AgentSpec.model_json_schema_with_capabilities([E2BSandbox])['$defs']
    assert sorted(definitions['spec_params_E2BSandbox']['properties']) == [
        'allow_internet_access',
        'authority',
        'defer_loading',
        'description',
        'desktop',
        'env',
        'id',
        'idle_timeout',
        'path_authority',
        'sandbox_timeout',
        'template',
        'working_dir',
    ]
    published = set(definitions['spec_params_E2BSandbox']['properties'])
    # Fields set outside `__init__`, such as the `_authority_ceiling` every capability has, aren't spec fields.
    assert published == {field.name for field in fields(E2BSandbox) if field.init} - {
        'client',
        'network_options',
    }


def test_from_spec_forwards_the_spec_fields() -> None:
    spec_fields: dict[str, Any] = {
        'id': 'e2b',
        'description': 'a sandbox',
        'template': 'base',
        'allow_internet_access': False,
        'sandbox_timeout': 120,
        'idle_timeout': 60,
        'working_dir': '/work',
        'env': {'FOO': 'bar'},
        'desktop': (1280, 800),
    }
    assert E2BSandbox[None].from_spec(**spec_fields) == E2BSandbox[None](**spec_fields)


def test_capability_uses_workspace_contract() -> None:
    capability = E2BSandbox()
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    backend = capability.get_workspace(ctx, ref=WorkspaceRef(provider='e2b', id='known'))
    assert isinstance(backend, E2BSandboxBackend)
    assert backend.ref == WorkspaceRef(provider='e2b', id='known')


async def test_foreign_reference_is_rejected(fake_e2b: FakeE2B) -> None:
    foreign = WorkspaceRef(provider='modal', id='other')
    message = re.escape("unsupported workspace provider 'modal'; expected 'e2b'")
    with pytest.raises(ValueError, match=message):
        E2BSandboxBackend(ref=foreign)
    with pytest.raises(ValueError, match=message):
        E2BSandbox().backend(foreign)
    with pytest.raises(ValueError, match=message):
        await E2BSandbox().destroy(foreign)
    assert not fake_e2b.sandboxes


@pytest.mark.parametrize('env', [{'PORT': 3000}, {1: 'one'}, {'TOKEN': None}])
def test_non_string_env_fails_at_construction(env: dict[object, object]) -> None:
    with pytest.raises(TypeError, match='env keys and values must be strings'):
        E2BSandboxBackend(env=env)  # pyright: ignore[reportArgumentType]
    with pytest.raises(UserError, match=r'^`env` keys and values must be strings\.$'):
        E2BSandbox(env=env)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize('sandbox_timeout', [0, -1, 1.5, True])
def test_backend_rejects_an_invalid_sandbox_timeout(sandbox_timeout: object) -> None:
    with pytest.raises(ValueError, match='sandbox_timeout must be an integer of at least 1'):
        E2BSandboxBackend(sandbox_timeout=sandbox_timeout)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'working_dir': 'repo'}, "working_dir must be an absolute POSIX path or None, got 'repo'"),
        ({'sandbox_timeout': 0}, 'sandbox_timeout must be an integer of at least 1, got 0'),
        ({'sandbox_timeout': 1.5}, 'sandbox_timeout must be an integer of at least 1, got 1.5'),
        ({'idle_timeout': 0}, 'idle_timeout must be an integer of at least 1 or None, got 0'),
        (
            {'defer_loading': True, 'id': 'e2b'},
            (
                '`E2BSandbox` does not support `defer_loading=True`: '
                'the workspace is selected before deferred capabilities load.'
            ),
        ),
    ],
)
def test_invalid_settings_fail_at_construction(settings: dict[str, object], message: str) -> None:
    with pytest.raises(UserError, match=re.escape(message)):
        E2BSandbox(**settings)  # pyright: ignore[reportArgumentType]


def test_capability_declines_foreign_reference() -> None:
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    assert E2BSandbox().get_workspace(ctx, ref=WorkspaceRef(provider='modal', id='other')) is None


async def test_native_handle_is_exposed_without_creation(fake_e2b: FakeE2B) -> None:
    seed_backend = E2BSandboxBackend()
    native = await seed_backend.get_sandbox()
    fake_e2b.create_calls.clear()
    backend = E2BSandboxBackend(sandbox=native)
    assert backend.ref == WorkspaceRef(provider='e2b', id='sbx-1')
    assert await backend.get_sandbox() is native
    assert not fake_e2b.create_calls
    with pytest.raises(ValueError, match='either `sandbox` or `ref`'):
        E2BSandboxBackend(sandbox=native, ref=WorkspaceRef(provider='e2b', id='other'))


@pytest.mark.parametrize('anyio_backend', ['trio'])
@pytest.mark.parametrize(
    'operation', ['run', 'read_bytes', 'write_bytes', 'stat', 'list_dir', 'make_dir', 'remove', 'exists', 'working_dir']
)
async def test_a_passed_in_sandbox_is_returned_on_trio_but_not_used(
    fake_e2b: FakeE2B, anyio_backend: str, operation: str
) -> None:
    # Handing back a sandbox the caller already has makes no E2B request, so `get_sandbox()` is not
    # refused on Trio; the backend's own operations make requests, so they are.
    native = fake_e2b.new_sandbox('sbx-1', None)
    backend = E2BSandboxBackend(sandbox=native)  # pyright: ignore[reportArgumentType]
    assert await backend.get_sandbox() is native
    operations: dict[str, Callable[[], Awaitable[object]]] = {
        'run': lambda: backend.run(['true']),
        'read_bytes': lambda: backend.read_bytes('/file'),
        'write_bytes': lambda: backend.write_bytes('/file', b'data'),
        'stat': lambda: backend.stat('/file'),
        'list_dir': lambda: backend.list_dir('/'),
        'make_dir': lambda: backend.make_dir('/dir'),
        'remove': lambda: backend.remove('/file'),
        'exists': lambda: backend.exists('/file'),
        'working_dir': backend.working_dir,
    }
    with pytest.raises(UserError, match='E2B needs the asyncio event loop'):
        await operations[operation]()
    assert not native.files.users
    assert not native.commands.calls


async def test_agent_without_workspace_use_does_not_create(fake_e2b: FakeE2B) -> None:
    agent = Agent(TestModel(custom_output_text='done'), capabilities=[E2BSandbox()])
    result = await agent.run('hello')
    assert result.output == 'done'
    assert not fake_e2b.create_calls


async def test_concurrent_first_use_creates_once(fake_e2b: FakeE2B) -> None:
    backend = E2BSandboxBackend()
    results: list[object] = []

    async def acquire() -> None:
        results.append(await backend.get_sandbox())

    async with anyio.create_task_group() as tg:
        tg.start_soon(acquire)
        tg.start_soon(acquire)

    assert len(fake_e2b.create_calls) == 1
    assert results[0] is results[1]


async def test_capability_forwards_creation_options_and_run_does_not_kill(fake_e2b: FakeE2B) -> None:
    capability = E2BSandbox(
        template='base',
        sandbox_timeout=120,
        idle_timeout=60,
        working_dir='/work',
        env={'FOO': 'bar'},
        allow_internet_access=False,
        network_options={'rules': {'github.com': [{'transform': {'headers': {'Authorization': 'Basic secret'}}}]}},
    )
    assert 'secret' not in repr(capability)
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[capability])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    result = await agent.run('run', deps=None)
    assert 'ok' in result.output
    call = fake_e2b.create_calls[0]
    assert (call.template, call.timeout, call.envs, call.allow_internet_access) == ('base', 60, {'FOO': 'bar'}, False)
    assert call.network == {'rules': {'github.com': [{'transform': {'headers': {'Authorization': 'Basic secret'}}}]}}
    assert fake_e2b.sandboxes[0].commands.calls[-1].cwd == '/work'
    assert result.workspace is not None and result.workspace.ref is not None
    await capability.backend(result.workspace.ref).get_sandbox()
    assert fake_e2b.connect_calls == [('sbx-1', 60)]
    assert fake_e2b.sandboxes[0].killed is False
    assert isinstance(result.workspace, Workspace)
    backend = result.workspace.backend
    assert isinstance(backend, E2BSandboxBackend)
    native = await backend.get_sandbox()
    await native.kill()
    assert fake_e2b.sandboxes[0].killed is True


async def test_explicit_ref_uses_attach_even_with_creation_options(fake_e2b: FakeE2B) -> None:
    capability = E2BSandbox(template='base', env={'FOO': 'bar'})
    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    backend = capability.get_workspace(ctx, ref=WorkspaceRef(provider='e2b', id='existing'))
    assert isinstance(backend, E2BSandboxBackend)
    await backend.get_sandbox()
    assert fake_e2b.connect_calls == [('existing', 3_600)]
    assert not fake_e2b.create_calls


async def test_post_acquisition_operations_overlap(fake_e2b: FakeE2B) -> None:
    backend = E2BSandboxBackend()
    await backend.get_sandbox()
    fake_e2b.command_hangs = True

    async def run_command() -> None:
        await backend.run(['sleep', '1'])

    async with anyio.create_task_group() as tg:
        tg.start_soon(run_command)
        tg.start_soon(run_command)
        await anyio.wait_all_tasks_blocked()
        assert len(fake_e2b.sandboxes[0].commands.calls) == 2
        tg.cancel_scope.cancel()
    calls = fake_e2b.sandboxes[0].commands.calls
    assert len([call for call in calls if call.command.startswith('setsid sh -c ')]) == 2
    assert len(fake_e2b.sandboxes[0].commands.group_stops) == 2


async def test_agent_preserves_explicit_read_only_workspace(fake_e2b: FakeE2B) -> None:
    backend = E2BSandboxBackend()
    facade = ReadOnlyWorkspace(Workspace(backend))
    agent = Agent(TestModel(call_tools=['check_workspace']), capabilities=[E2BSandbox()])

    @agent.tool
    async def check_workspace(ctx: RunContext[object]) -> str:
        assert ctx.workspace is facade
        with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
            await ctx.workspace.run(['echo', 'blocked'])
        return 'checked'

    result = await agent.run('check', workspace=facade)
    assert 'checked' in result.output
    assert result.workspace is facade
    assert not fake_e2b.create_calls


async def test_failed_acquisition_can_retry(fake_e2b: FakeE2B) -> None:
    backend = E2BSandboxBackend()
    fake_e2b.create_error = SandboxException('temporary')
    with pytest.raises(WorkspaceError, match='temporary'):
        await backend.get_sandbox()
    fake_e2b.create_error = None
    assert await backend.get_sandbox() is fake_e2b.sandboxes[0]
    assert len(fake_e2b.create_calls) == 2


async def test_cancelled_creation_keeps_the_sandbox_it_made(fake_e2b: FakeE2B) -> None:
    # E2B can make the sandbox before its response arrives. A caller cancelled in between still
    # records it, so `ref` names it and a retry reuses it instead of creating a second one.
    fake_e2b.create_response_held = held = anyio.Event()
    backend = E2BSandboxBackend()
    cancelled: list[bool] = []

    async def acquire() -> None:
        try:
            await backend.get_sandbox()
        except anyio.get_cancelled_exc_class():
            cancelled.append(True)
            raise

    async with anyio.create_task_group() as tg:
        tg.start_soon(acquire)
        with anyio.fail_after(5):
            while not fake_e2b.sandboxes:
                await anyio.sleep(0)
        tg.cancel_scope.cancel()
        held.set()

    assert cancelled == [True]
    assert backend.ref == WorkspaceRef(provider='e2b', id='sbx-1')
    assert await backend.get_sandbox() is fake_e2b.sandboxes[0]
    assert len(fake_e2b.create_calls) == 1


async def test_native_cancellation_during_creation_retains_sandbox(fake_e2b: FakeE2B) -> None:
    fake_e2b.create_response_held = held = anyio.Event()
    backend = E2BSandboxBackend()
    first = asyncio.create_task(backend.get_sandbox())
    with anyio.fail_after(5):
        while not fake_e2b.sandboxes:
            await anyio.sleep(0)
        first.cancel()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        held.set()
        assert await backend.get_sandbox() is fake_e2b.sandboxes[0]
    assert backend.ref == WorkspaceRef(provider='e2b', id='sbx-1')
    assert len(fake_e2b.create_calls) == 1


async def test_acquisition_failing_after_its_caller_left_is_retrieved(fake_e2b: FakeE2B) -> None:
    # The acquisition task outlives a cancelled caller; its later failure must not surface as
    # asyncio's "Task exception was never retrieved".
    fake_e2b.create_response_held = held = anyio.Event()
    backend = E2BSandboxBackend(working_dir='/work')
    loop = asyncio.get_running_loop()
    unhandled: list[dict[str, Any]] = []
    loop.set_exception_handler(lambda _, context: unhandled.append(context))
    try:
        caller = asyncio.create_task(backend.get_sandbox())
        with anyio.fail_after(30):
            while not fake_e2b.sandboxes:
                await anyio.sleep(0)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            (acquisition,) = [task for task in asyncio.all_tasks() if task.get_name() == 'e2b-sandbox-acquisition']
            fake_e2b.fs_error = SandboxException('input/output error')
            held.set()
            await asyncio.wait([acquisition])
        del acquisition
        gc.collect()
    finally:
        loop.set_exception_handler(None)
    assert unhandled == []


async def test_agent_runs_without_history_create_fresh_workspaces(fake_e2b: FakeE2B) -> None:
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[E2BSandbox()])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['printf', 'ok'])).stdout

    await agent.run('go')
    await agent.run('go')
    assert len(fake_e2b.sandboxes) == 2


async def test_agent_history_attaches_same_workspace(fake_e2b: FakeE2B) -> None:
    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        request = messages[-1]
        if isinstance(request, ModelRequest) and any(isinstance(part, ToolReturnPart) for part in request.parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='run_command', args={}, tool_call_id='call')])

    agent = Agent(FunctionModel(model), capabilities=[E2BSandbox()])
    tool_results: list[str] = []

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        if await ctx.workspace.exists('/marker.txt'):
            result = await ctx.workspace.read_text('/marker.txt')
        else:
            await ctx.workspace.write_text('/marker.txt', 'persisted')
            result = 'created'
        tool_results.append(result)
        return result

    first = await agent.run('go')
    second = await agent.run('go', message_history=first.all_messages())
    assert first.output == 'done'
    assert second.output == 'done'
    assert tool_results == ['created', 'persisted']
    assert len(fake_e2b.sandboxes) == 1
    assert first.workspace.ref is not None
    assert fake_e2b.connect_calls == [('sbx-1', 3_600)]


@posix_only
async def test_coder_works_in_the_sandbox(fake_e2b: FakeE2B, tmp_path: Path) -> None:
    # Host mode: the fake sandbox runs commands and file calls under `tmp_path`, so the model's
    # shell and file tools are observable end to end.
    fake_e2b.host_root = tmp_path.resolve()
    shell_output, read_output = await call_tools(
        [E2BSandbox(), Coder()],
        [('shell', {'command': 'echo made-in-sandbox > note.txt'}), ('read_file', {'path': 'note.txt'})],
    )
    assert '"exit_code": 0' in shell_output
    assert 'made-in-sandbox' in read_output
    assert (tmp_path / 'note.txt').read_text() == 'made-in-sandbox\n'
    assert len(fake_e2b.sandboxes) == 1


@pytest.mark.parametrize('anyio_backend', ['trio'])
@pytest.mark.parametrize(
    'operation',
    [
        'run',
        'read_bytes',
        'write_bytes',
        'stat',
        'list_dir',
        'make_dir',
        'remove',
        'exists',
        'working_dir',
        'relative_path',
        'get_sandbox',
        'attach',
        'destroy',
    ],
)
async def test_every_operation_needs_asyncio(fake_e2b: FakeE2B, anyio_backend: str, operation: str) -> None:
    # Every E2B SDK request runs under `asyncio.wait_for`, which fails on Trio with 'no running event loop',
    # so Trio gets a clear error before anything reaches E2B, and no sandbox is created.
    backend = E2BSandboxBackend()
    ref = WorkspaceRef(provider='e2b', id='sbx-1')
    # A lookup, not an if/else chain: an id that matches no entry fails instead of reusing another case.
    operations: dict[str, Callable[[], Awaitable[object]]] = {
        'run': lambda: backend.run(['true']),
        'read_bytes': lambda: backend.read_bytes('/file'),
        'write_bytes': lambda: backend.write_bytes('/file', b'data'),
        'stat': lambda: backend.stat('/file'),
        'list_dir': lambda: backend.list_dir('/'),
        'make_dir': lambda: backend.make_dir('/dir'),
        'remove': lambda: backend.remove('/file'),
        'exists': lambda: backend.exists('/file'),
        'working_dir': backend.working_dir,
        'relative_path': lambda: Workspace(backend).read_text('file'),
        'get_sandbox': backend.get_sandbox,
        'attach': E2BSandboxBackend(ref=ref).get_sandbox,
        'destroy': lambda: E2BSandbox().destroy(ref),
    }
    with pytest.raises(UserError, match='E2B needs the asyncio event loop'):
        await operations[operation]()
    assert not fake_e2b.create_calls
    assert not fake_e2b.connect_calls


async def test_creating_and_attaching_are_traced_under_the_call_that_needed_them(
    fake_e2b: FakeE2B, instrumented: Instrumented
) -> None:
    """Starting a sandbox is slow setup, so it gets its own span inside the call that needed it.

    The child's duration is what startup cost, and the rest of the call's span is the operation.
    """
    instrumentation, exporter = instrumented(False)
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[instrumentation])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    created = E2BSandboxBackend()
    await agent.run('go', workspace=created)
    assert created.ref is not None
    # Outside a run, as on `result.workspace` after it, attaching records nothing.
    await E2BSandboxBackend(ref=created.ref).get_sandbox()
    await agent.run('go', workspace=E2BSandboxBackend(ref=created.ref))
    fake_e2b.create_error = SandboxException('template sensitive-template-name not found')
    with pytest.raises(WorkspaceError):
        await agent.run('go', workspace=E2BSandboxBackend())
    # Startup that fails once the sandbox exists still names it, so the billed sandbox can be found.
    fake_e2b.create_error = None
    fake_e2b.fs_error = SandboxException('mkdir refused')
    with pytest.raises(WorkspaceError):
        await agent.run('go', workspace=E2BSandboxBackend(working_dir='/work'))

    spans = sorted(exporter.get_finished_spans(), key=lambda span: span.start_time or 0)
    names: dict[int, str] = {}
    for span in spans:
        context = span.get_span_context()
        assert context is not None
        names[context.span_id] = span.name
    shapes = [
        (
            span.name,
            names.get(span.parent.span_id) if span.parent is not None else None,
            span.status.status_code.name,
            dict(span.attributes or {}),
        )
        for span in spans
        if span.name in ('workspace create', 'workspace attach')
    ]
    assert shapes == snapshot(
        [
            (
                'workspace create',
                'workspace run',
                'UNSET',
                {'pydantic_ai.workspace.provider': 'e2b', 'pydantic_ai.workspace.id': 'sbx-1'},
            ),
            (
                'workspace attach',
                'workspace run',
                'UNSET',
                {'pydantic_ai.workspace.provider': 'e2b', 'pydantic_ai.workspace.id': 'sbx-1'},
            ),
            (
                'workspace create',
                'workspace run',
                'ERROR',
                {
                    'pydantic_ai.workspace.provider': 'e2b',
                    'error.type': 'pydantic_ai.workspaces.protocol.WorkspaceError',
                },
            ),
            (
                'workspace create',
                'workspace run',
                'ERROR',
                {
                    'pydantic_ai.workspace.provider': 'e2b',
                    'pydantic_ai.workspace.id': 'sbx-2',
                    'error.type': 'pydantic_ai.workspaces.protocol.WorkspaceError',
                },
            ),
        ]
    )

    exported = [
        (span.name, dict(span.attributes or {}), [(event.name, dict(event.attributes or {})) for event in span.events])
        for span in spans
    ]
    assert 'sensitive-template-name' not in repr(exported)
    assert all('sensitive-template-name' not in (span.status.description or '') for span in spans)


async def test_backend_without_ref_creates_a_fresh_sandbox_with_capability_options(fake_e2b: FakeE2B) -> None:
    network: SandboxNetworkOpts = {'allow_public_traffic': False}
    capability = E2BSandbox(
        client=fake_e2b.client('a'),
        template='coding',
        allow_internet_access=False,
        sandbox_timeout=1800,
        working_dir='/work',
        env={'A': 'b'},
        network_options=network,
    )
    provider: SandboxProvider = capability
    assert isinstance(provider, SupportsSandboxStatus)
    assert isinstance(provider, SupportsSandboxSleep)
    backend = capability.backend()
    assert backend.ref is None
    assert not fake_e2b.create_calls

    await backend.get_sandbox()
    assert backend.ref == WorkspaceRef(provider='e2b', id='sbx-1')
    assert fake_e2b.clients == ['a']
    assert fake_e2b.create_calls[0].template == 'coding'
    assert fake_e2b.create_calls[0].allow_internet_access is False
    assert fake_e2b.create_calls[0].timeout == 1800
    assert fake_e2b.create_calls[0].envs == {'A': 'b'}
    assert fake_e2b.create_calls[0].network == network


async def test_status_reads_state_without_waking_and_maps_errors(fake_e2b: FakeE2B) -> None:
    provider = E2BSandbox(client=fake_e2b.client('a'))
    sandbox = fake_e2b.new_sandbox('sbx-1')
    ref = WorkspaceRef(provider='e2b', id=sandbox.sandbox_id)

    assert await provider.status(ref) == 'running'
    sandbox.state = 'paused'
    assert await provider.status(ref) == 'stopped'
    sandbox.state = 'weird-provider-state'
    assert await provider.status(ref) == 'unknown'
    assert not fake_e2b.connect_calls

    await provider.destroy(ref)
    assert await provider.status(ref) == 'missing'
    assert await provider.status(WorkspaceRef(provider='e2b', id='never-existed')) == 'missing'

    fake_e2b.get_info_error = AuthenticationException('bad key')
    with pytest.raises(WorkspaceAccessError):
        await provider.status(ref)
    fake_e2b.get_info_error = SandboxException('403: forbidden', status_code=403)
    with pytest.raises(WorkspaceAccessError):
        await provider.status(ref)
    fake_e2b.get_info_error = SandboxException('502: bad gateway', status_code=502)
    with pytest.raises(SandboxException, match='502'):
        await provider.status(ref)
    fake_e2b.get_info_error = None

    with pytest.raises(ValueError, match="expected 'e2b'"):
        await provider.status(WorkspaceRef(provider='other', id='sbx-1'))
    with pytest.raises(ValueError, match='cannot be empty'):
        await provider.status(WorkspaceRef(provider='e2b', id=' '))
    with pytest.raises(ValueError, match='cannot be empty'):
        await provider.destroy(WorkspaceRef(provider='e2b', id=' '))


async def test_sleep_and_wake_lifecycle_and_errors(fake_e2b: FakeE2B) -> None:
    provider = E2BSandbox(client=fake_e2b.client('a'), sandbox_timeout=3600, idle_timeout=600)
    sandbox = fake_e2b.new_sandbox('sbx-1')
    ref = WorkspaceRef(provider='e2b', id=sandbox.sandbox_id)

    await provider.sleep(ref)
    assert sandbox.state == 'paused'
    assert not fake_e2b.connect_calls
    # Already paused succeeds quietly without connecting.
    await provider.sleep(ref)
    assert not fake_e2b.connect_calls

    await provider.wake(ref)
    assert sandbox.state == 'running'
    assert fake_e2b.connect_calls == [('sbx-1', 600)]

    # Destroy maps 403 to WorkspaceAccessError and propagates transient errors.
    fake_e2b.kill_error = SandboxException('403: forbidden', status_code=403)
    with pytest.raises(WorkspaceAccessError):
        await provider.destroy(ref)
    fake_e2b.kill_error = SandboxException('502: bad gateway', status_code=502)
    with pytest.raises(SandboxException, match='502'):
        await provider.destroy(ref)
    fake_e2b.kill_error = None

    await provider.destroy(ref)
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(ref)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(ref)

    fake_e2b.pause_error = AuthenticationException('bad key')
    with pytest.raises(WorkspaceAccessError):
        await provider.sleep(ref)
    fake_e2b.pause_error = SandboxException('403: forbidden', status_code=403)
    with pytest.raises(WorkspaceAccessError):
        await provider.sleep(ref)
    fake_e2b.pause_error = SandboxException('500: error', status_code=500)
    with pytest.raises(SandboxException, match='500'):
        await provider.sleep(ref)
    fake_e2b.pause_error = None

    fake_e2b.connect_error = AuthenticationException('bad key')
    with pytest.raises(WorkspaceAccessError):
        await provider.wake(ref)
    fake_e2b.connect_error = SandboxException('403: forbidden', status_code=403)
    with pytest.raises(WorkspaceAccessError):
        await provider.wake(ref)
    fake_e2b.connect_error = SandboxException('400: Timeout cannot be greater than 1 hours', status_code=400)
    with pytest.raises(WorkspaceUnavailableError, match='Hobby plans allow at most 3600 seconds'):
        await provider.wake(ref)
    fake_e2b.connect_error = RateLimitException('slow down')
    with pytest.raises(RateLimitException, match='slow down'):
        await provider.wake(ref)
