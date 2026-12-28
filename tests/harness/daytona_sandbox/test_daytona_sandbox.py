"""Public Daytona workspace capability tests."""

from __future__ import annotations

import asyncio
import os
import re
from pathlib import Path
from typing import Any

import anyio
import daytona
import pytest

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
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
    WorkspaceError,
    WorkspaceGoneError,
    WorkspaceReadOnlyError,
    WorkspaceRef,
)
from pydantic_ai_harness import SandboxProvider, SupportsSandboxSleep, SupportsSandboxStatus
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.daytona_sandbox import DaytonaSandbox, DaytonaSandboxBackend
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._recording_durability import TokenDrawingDurability
from .._tool_calls import call_tools
from .fake_daytona import FakeDaytona

pytestmark = pytest.mark.anyio(backends=['asyncio'])
posix_only = pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host')


def test_capability_repr_hides_command_environment() -> None:
    assert 'secret-sentinel' not in repr(DaytonaSandbox(env={'TOKEN': 'secret-sentinel'}))


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


@pytest.mark.parametrize(('idle_timeout', 'auto_stop_interval'), [(1800, 30), (0, 0), (None, None)])
async def test_capability_is_lazy_and_forwards_options(
    fake_daytona: FakeDaytona, idle_timeout: int | None, auto_stop_interval: int | None
) -> None:
    capability = DaytonaSandbox(
        snapshot='python',
        idle_timeout=idle_timeout,
        working_dir='/work',
        env={'A': 'b'},
        secrets={'GH_TOKEN': 'github-token'},
        allow_internet_access=False,
    )
    backend = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(backend, DaytonaSandboxBackend)
    assert not fake_daytona.create_params
    assert await backend.working_dir() == '/work'
    params = fake_daytona.create_params[0]
    assert (
        params.snapshot,
        params.auto_stop_interval,
        params.env_vars,
        params.secrets,
        params.network_block_all,
    ) == ('python', auto_stop_interval, {'A': 'b'}, {'GH_TOKEN': 'github-token'}, True)


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'working_dir': 'repo'}, 'working_dir must be an absolute POSIX path'),
        ({'idle_timeout': -1}, 'idle_timeout must be an integer of at least 0'),
        ({'idle_timeout': 1.5}, 'idle_timeout must be an integer of at least 0'),
        ({'idle_timeout': 90}, 'whole minutes'),
        ({'defer_loading': True, 'id': 'sandbox'}, 'does not support `defer_loading=True`'),
        ({'secrets': ['GH_TOKEN']}, r'^`secrets` maps environment variable names to Secret names'),
        ({'secrets': 'GH_TOKEN'}, r'^`secrets` maps environment variable names to Secret names'),
        ({'secrets': {'GH_TOKEN': 1}}, r'^`secrets` maps environment variable names to Secret names'),
        ({'secrets': {1: 'github-token'}}, r'^`secrets` maps environment variable names to Secret names'),
        (
            {'secrets': {'GH_TOKEN': 'github-token'}, 'env': {'GH_TOKEN': 'x'}},
            r'^GH_TOKEN cannot be in both `env` and `secrets`\.$',
        ),
    ],
)
def test_invalid_settings_fail_at_construction(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(UserError, match=message):
        DaytonaSandbox(**settings)


@pytest.mark.parametrize('env', [{'PORT': 3000}, {1: 'one'}, {'TOKEN': None}])
def test_non_string_env_fails_at_construction(env: dict[object, object]) -> None:
    with pytest.raises(TypeError, match='env keys and values must be strings'):
        DaytonaSandboxBackend(env=env)  # pyright: ignore[reportArgumentType]


async def test_explicit_ref_attaches_without_creation(fake_daytona: FakeDaytona) -> None:
    existing = fake_daytona.sandbox('existing')
    backend = DaytonaSandboxBackend(ref=WorkspaceRef(provider='daytona', id=existing.id))
    await backend.get_sandbox()
    assert backend.ref == WorkspaceRef(provider='daytona', id=existing.id)
    assert not fake_daytona.create_params


async def test_foreign_ref_is_declined_and_backend_rejects_it() -> None:
    assert DaytonaSandbox().get_workspace(_ctx(), ref=WorkspaceRef(provider='other', id='x')) is None
    with pytest.raises(ValueError, match="expected 'daytona'"):
        DaytonaSandboxBackend(ref=WorkspaceRef(provider='other', id='x'))


async def test_destroy_rejects_a_foreign_or_blank_ref(fake_daytona: FakeDaytona) -> None:
    with pytest.raises(ValueError, match=r"^unsupported workspace provider 'other'; expected 'daytona'$"):
        await DaytonaSandbox().destroy(WorkspaceRef(provider='other', id='x'))
    with pytest.raises(ValueError, match=r'^Daytona workspace ref id cannot be empty$'):
        await DaytonaSandbox().destroy(WorkspaceRef(provider='daytona', id=' '))
    assert fake_daytona.opened_clients == 0


async def test_destroy_with_a_supplied_client_leaves_it_open(fake_daytona: FakeDaytona) -> None:
    sandbox = fake_daytona.sandbox()
    capability = DaytonaSandbox[None](client=daytona.AsyncDaytona())
    await capability.destroy(WorkspaceRef(provider='daytona', id=sandbox.id))
    assert sandbox.state == daytona.SandboxState.DESTROYING
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (1, 0)


async def test_backend_for_a_ref_attaches_with_the_capability_settings(fake_daytona: FakeDaytona) -> None:
    existing = fake_daytona.sandbox('existing')
    capability = DaytonaSandbox[None](working_dir='/work', env={'A': 'b'})
    backend = capability.backend(WorkspaceRef(provider='daytona', id=existing.id))
    assert await backend.working_dir() == '/work'
    await backend.run(['true'])
    assert 'A=b' in existing.process_command
    assert not fake_daytona.create_params


async def test_native_ref_conflict_and_native_identity(fake_daytona: FakeDaytona) -> None:
    seed = DaytonaSandboxBackend()
    native = await seed.get_sandbox()
    backend = DaytonaSandboxBackend(sandbox=native)
    assert await backend.get_sandbox() is native
    assert backend.ref == WorkspaceRef(provider='daytona', id=native.id)
    with pytest.raises(ValueError, match='either `sandbox` or `ref`'):
        DaytonaSandboxBackend(sandbox=native, ref=backend.ref)


async def test_agent_without_workspace_use_does_not_create(fake_daytona: FakeDaytona) -> None:
    result = await Agent(TestModel(custom_output_text='done'), capabilities=[DaytonaSandbox()]).run('hello')
    assert result.output == 'done'
    assert not fake_daytona.create_params


async def test_agent_runs_create_fresh_resources_without_history(fake_daytona: FakeDaytona) -> None:
    agent = Agent(TestModel(call_tools=['run_command']), capabilities=[DaytonaSandbox()])

    @agent.tool
    async def run_command(ctx: RunContext[object]) -> str:
        return (await ctx.workspace.run(['echo', 'ok'])).stdout

    await agent.run('run')
    await agent.run('run')
    assert len(fake_daytona.create_params) == 2


async def test_agent_history_attaches_persisted_workspace(fake_daytona: FakeDaytona) -> None:
    def model(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if isinstance(messages[-1], ModelRequest) and any(isinstance(p, ToolReturnPart) for p in messages[-1].parts):
            return ModelResponse(parts=[TextPart(content='done')])
        return ModelResponse(parts=[ToolCallPart(tool_name='remember', args={}, tool_call_id='call')])

    agent = Agent(FunctionModel(model), capabilities=[DaytonaSandbox()])

    @agent.tool
    async def remember(ctx: RunContext[object]) -> str:
        if await ctx.workspace.exists('/marker'):
            return (await ctx.workspace.read_bytes('/marker')).decode()
        await ctx.workspace.write_bytes('/marker', b'saved')
        return 'created'

    first = await agent.run('remember')
    second = await agent.run('continue', message_history=first.all_messages())
    assert 'done' in first.output and 'done' in second.output
    assert fake_daytona.create_params and len(fake_daytona.create_params) == 1
    assert len(fake_daytona.sandboxes) == 1
    assert fake_daytona.sandboxes[0].start_calls == [60]


async def test_read_only_facade_identity_and_denied_command(fake_daytona: FakeDaytona) -> None:
    backend = DaytonaSandboxBackend()
    facade = ReadOnlyWorkspace(Workspace(backend))
    agent = Agent(TestModel(call_tools=['check']), capabilities=[DaytonaSandbox()])

    @agent.tool
    async def check(ctx: RunContext[object]) -> str:
        assert ctx.workspace is facade
        with pytest.raises(WorkspaceReadOnlyError, match='read-only'):
            await ctx.workspace.run(['echo', 'blocked'])
        return 'ok'

    result = await agent.run('check', workspace=facade)
    assert result.workspace is facade
    assert 'ok' in result.output
    assert not fake_daytona.create_params


async def test_concurrent_acquisition_and_operation_overlap(fake_daytona: FakeDaytona) -> None:
    backend = DaytonaSandboxBackend()
    results: list[object] = []

    async def acquire() -> None:
        results.append(await backend.get_sandbox())

    async with anyio.create_task_group() as tg:
        tg.start_soon(acquire)
        tg.start_soon(acquire)
    assert len(fake_daytona.create_params) == 1
    assert results[0] is results[1]


async def _touch(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_bytes('/note', b'kept')
    return 'ok'


async def test_cancelled_run_closes_owned_client_mid_command(fake_daytona: FakeDaytona) -> None:
    async def long_command(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['sleep', '30'])).stdout

    agent = Agent(
        TestModel(call_tools=['long_command']),
        deps_type=type(None),
        tools=[long_command],
        capabilities=[DaytonaSandbox()],
    )
    task = asyncio.create_task(agent.run('go'))
    with anyio.fail_after(5):
        while not fake_daytona.sandboxes:
            await asyncio.sleep(0)
        sandbox = fake_daytona.sandboxes[0]
        sandbox.process_hangs = True
        await sandbox.process_status_polled.wait()
    task.cancel()
    # Promptly: the run's client close must not wait on the command it is cancelling.
    with anyio.fail_after(10), pytest.raises(asyncio.CancelledError):
        await task
    assert fake_daytona.closed_clients == 1
    assert sandbox.process_sessions == set()


async def test_run_closes_the_client_it_opened_and_the_result_workspace_reopens(fake_daytona: FakeDaytona) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[DaytonaSandbox()]
    )
    result = await agent.run('go')
    # The run keeps one client across its operations and closes it at the end.
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (1, 1)

    # After the run nothing would close the backend, so each operation closes its own client.
    assert await result.workspace.read_bytes('/note') == b'kept'
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (2, 2)
    assert len(fake_daytona.sandboxes) == 1


async def test_backend_used_outside_a_run_closes_its_client_after_each_operation(fake_daytona: FakeDaytona) -> None:
    # What a Temporal activity does: rebuild the backend from the ref, use it, and drop it.
    backend = DaytonaSandbox[None]().get_workspace(_ctx(), ref=None)
    assert isinstance(backend, DaytonaSandboxBackend)
    await backend.write_bytes('/note', b'hi')
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (1, 1)

    attached = DaytonaSandbox[None]().get_workspace(_ctx(), ref=backend.ref)
    assert isinstance(attached, DaytonaSandboxBackend)
    # One operation, however many requests it makes, and concurrent operations share one client,
    # closed once the last of them ends.
    first, second = await asyncio.gather(attached.read_bytes('/note'), attached.exists('/note'))
    assert (first, second) == (b'hi', True)
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (2, 2)


@pytest.mark.parametrize('anyio_backend', ['trio'])
async def test_trio_is_refused_before_any_daytona_call(fake_daytona: FakeDaytona) -> None:
    """The Daytona SDK runs its calls on asyncio tasks, so Trio gets a clear `UserError` instead."""
    message = r'^Daytona needs the asyncio event loop: the Daytona SDK runs its calls on asyncio tasks\.$'
    backend = DaytonaSandbox[None]().get_workspace(_ctx(), ref=None)
    assert isinstance(backend, DaytonaSandboxBackend)
    with pytest.raises(UserError, match=message):
        await backend.run(['true'])
    with pytest.raises(UserError, match=message):
        await backend.read_bytes('/file')
    with pytest.raises(UserError, match=message):
        await backend.get_sandbox()
    with pytest.raises(UserError, match=message):
        await DaytonaSandbox[None]().destroy(WorkspaceRef(provider='daytona', id='target'))
    await backend.aclose()
    assert fake_daytona.opened_clients == 0


async def test_the_default_client_is_built_off_the_event_loop(
    fake_daytona: FakeDaytona, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real constructor checks for dotenv files, which the autouse blocking-call detector rejects on the event loop.
    def client() -> Any:
        os.stat('.')
        return fake_daytona.client()

    monkeypatch.setattr(daytona, 'AsyncDaytona', client)
    await DaytonaSandbox[None]().destroy(WorkspaceRef(provider='daytona', id='target'))
    assert fake_daytona.opened_clients == 1


@pytest.mark.parametrize('supplied', ['client', 'workspace'])
async def test_run_leaves_a_supplied_client_or_workspace_open(fake_daytona: FakeDaytona, supplied: str) -> None:
    capability = DaytonaSandbox[None](client=daytona.AsyncDaytona()) if supplied == 'client' else DaytonaSandbox[None]()
    workspace = DaytonaSandboxBackend() if supplied == 'workspace' else None
    agent = Agent(TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[capability])
    await agent.run('go', workspace=workspace)
    assert fake_daytona.closed_clients == 0


async def test_a_child_run_leaves_the_parent_runs_client_open(fake_daytona: FakeDaytona) -> None:
    child = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[DaytonaSandbox()]
    )
    closed_after_child: list[int] = []

    async def delegate(ctx: RunContext[None]) -> str:
        await child.run('go', workspace=ctx.workspace)
        closed_after_child.append(fake_daytona.closed_clients)
        return 'ok'

    parent = Agent(
        TestModel(call_tools=['_touch', 'delegate']),
        deps_type=type(None),
        tools=[_touch, delegate],
        capabilities=[DaytonaSandbox()],
    )
    await parent.run('go')
    assert closed_after_child == [0]
    assert fake_daytona.closed_clients == 1


@posix_only
async def test_coder_works_in_the_sandbox(fake_daytona: FakeDaytona, tmp_path: Path) -> None:
    fake_daytona.host_root = tmp_path.resolve()
    results = await call_tools(
        [DaytonaSandbox(), Coder()],
        [
            ('write_file', {'path': 'hello.py', 'content': "print('hi from the sandbox')\n"}),
            ('shell', {'command': 'python3 hello.py'}),
        ],
    )
    assert 'hi from the sandbox' in results[1]
    assert (tmp_path / 'hello.py').read_text() == "print('hi from the sandbox')\n"


def test_agent_spec_schema_publishes_the_spec_expressible_fields() -> None:
    definitions = AgentSpec.model_json_schema_with_capabilities([DaytonaSandbox])['$defs']
    assert sorted(definitions['spec_params_DaytonaSandbox']['properties']) == [
        'allow_internet_access',
        'authority',
        'defer_loading',
        'description',
        'desktop',
        'env',
        'id',
        'idle_timeout',
        'path_authority',
        'secrets',
        'snapshot',
        'working_dir',
    ]


def test_from_spec_forwards_the_spec_fields() -> None:
    spec_fields: dict[str, Any] = {
        'id': 'sandbox',
        'description': 'a sandbox',
        'working_dir': '/work',
        'env': {'FOO': 'bar'},
        'secrets': {'GH_TOKEN': 'github-token'},
        'snapshot': 'base',
        'idle_timeout': 1800,
        'allow_internet_access': False,
        'desktop': (1280, 800),
    }
    assert DaytonaSandbox[None].from_spec(**spec_fields) == DaytonaSandbox[None](**spec_fields)


def _durable_agent(durability: TokenDrawingDurability) -> Agent[None, str]:
    """An agent whose `ensure` runs as a unit that rebuilds the backend, as on a worker in another process."""
    return Agent(TestModel(), name='daytona_retry', capabilities=[DaytonaSandbox(), durability])


async def _crash_after_create(fake_daytona: FakeDaytona, agent: Agent[None, str]) -> None:
    """Run the agent until its `ensure` dies after Daytona created the sandbox, before the ref was recorded."""
    fake_daytona.create_gate = gate = asyncio.Event()
    fake_daytona.create_started.clear()

    async def attempt() -> None:
        with pytest.raises(daytona.DaytonaConnectionError, match=r'^create response lost$'):
            await agent.run('go', run_id='run-1')

    async with anyio.create_task_group() as group:
        group.start_soon(attempt)
        # Hang guard only: an attempt that finds an existing sandbox by name never creates one.
        with anyio.fail_after(READINESS_WAIT_TIMEOUT):
            await fake_daytona.create_started.wait()
        # The reply is lost, and so is the lookup by name that would recover it.
        fake_daytona.lose_create_reply = True
        fake_daytona.get_error = daytona.DaytonaConnectionError('worker lost')
        gate.set()
    fake_daytona.create_gate = None
    fake_daytona.lose_create_reply = False
    fake_daytona.get_error = None


async def _retry(agent: Agent[None, str]) -> WorkspaceRef | None:
    return (await agent.run('go', run_id='run-1')).workspace.ref


async def test_a_retried_ensure_reuses_the_sandbox_a_crashed_attempt_created(fake_daytona: FakeDaytona) -> None:
    # The retry replays the token the crashed attempt drew, and its unit names the sandbox from it.
    agent = _durable_agent(durability := TokenDrawingDurability())
    await _crash_after_create(fake_daytona, agent)
    assert len(fake_daytona.sandboxes) == 1

    assert await _retry(agent) == WorkspaceRef(provider='daytona', id=fake_daytona.sandboxes[0].id)
    assert len(fake_daytona.sandboxes) == 1
    assert len(durability.tokens) == 1


@pytest.mark.parametrize('state', [daytona.SandboxState.STARTED, daytona.SandboxState.STARTING])
async def test_a_retry_waits_for_a_sandbox_that_is_started_or_starting(
    fake_daytona: FakeDaytona, state: daytona.SandboxState
) -> None:
    agent = _durable_agent(TokenDrawingDurability())
    await _crash_after_create(fake_daytona, agent)
    [sandbox] = fake_daytona.sandboxes
    # A slow create leaves the sandbox starting after the SDK stopped waiting for it.
    sandbox.state = state

    assert await _retry(agent) == WorkspaceRef(provider='daytona', id=sandbox.id)
    assert fake_daytona.sandboxes == [sandbox]
    assert sandbox.start_calls == []
    assert sandbox.state == daytona.SandboxState.STARTED


@pytest.mark.parametrize(
    'state', [daytona.SandboxState.STOPPED, daytona.SandboxState.ARCHIVED, daytona.SandboxState.PAUSED]
)
async def test_a_retry_starts_the_sandbox_daytona_stopped_since_the_crash(
    fake_daytona: FakeDaytona, state: daytona.SandboxState
) -> None:
    agent = _durable_agent(TokenDrawingDurability())
    await _crash_after_create(fake_daytona, agent)
    [sandbox] = fake_daytona.sandboxes
    # A retry can come long after the crash, once Daytona stopped the idle sandbox.
    sandbox.state = state

    assert await _retry(agent) == WorkspaceRef(provider='daytona', id=sandbox.id)
    assert fake_daytona.sandboxes == [sandbox]
    # Started once, with the backend's lifecycle timeout.
    assert sandbox.start_calls == [60.0]
    assert sandbox.state == daytona.SandboxState.STARTED


@pytest.mark.parametrize('state', [daytona.SandboxState.STOPPING, daytona.SandboxState.ARCHIVING])
async def test_a_retry_while_the_sandbox_changes_state_is_retried_once_it_settles(
    fake_daytona: FakeDaytona, state: daytona.SandboxState
) -> None:
    agent = _durable_agent(TokenDrawingDurability())
    await _crash_after_create(fake_daytona, agent)
    [sandbox] = fake_daytona.sandboxes
    sandbox.state = state

    # Daytona refuses a start mid-transition; the error isn't a `WorkspaceError`, so the engine retries.
    with pytest.raises(TimeoutError, match='is still changing state'):
        await _retry(agent)
    assert sandbox.start_calls == []

    sandbox.state = daytona.SandboxState.STOPPED
    assert await _retry(agent) == WorkspaceRef(provider='daytona', id=sandbox.id)
    assert fake_daytona.sandboxes == [sandbox]
    assert sandbox.start_calls == [60.0]


async def test_a_retry_creates_a_new_sandbox_when_the_crashed_one_is_being_deleted(fake_daytona: FakeDaytona) -> None:
    agent = _durable_agent(TokenDrawingDurability())
    await _crash_after_create(fake_daytona, agent)
    [deleted] = fake_daytona.sandboxes
    await deleted.delete()

    ref = await _retry(agent)
    [_, created] = fake_daytona.sandboxes
    assert ref == WorkspaceRef(provider='daytona', id=created.id)
    # The deleted sandbox may hold the run's name until Daytona finishes deleting it.
    assert created.name != deleted.name


async def test_executions_given_the_same_run_id_get_their_own_sandboxes(fake_daytona: FakeDaytona) -> None:
    agent = _durable_agent(durability := TokenDrawingDurability())
    first = await agent.run('go', run_id='chosen')
    durability.new_execution()
    second = await agent.run('go', run_id='chosen')
    assert first.workspace.ref != second.workspace.ref
    assert len({sandbox.name for sandbox in fake_daytona.sandboxes}) == 2


async def test_a_run_outside_durable_execution_names_its_sandbox_at_random(fake_daytona: FakeDaytona) -> None:
    agent = Agent(TestModel(), capabilities=[DaytonaSandbox()])
    for _ in range(2):
        await (await agent.run('go', run_id='chosen')).workspace.working_dir()
    names = [params.name for params in fake_daytona.create_params]
    assert len(set(names)) == 2
    assert all(re.fullmatch(r'pydantic-ai-[0-9a-f]{32}', name or '') for name in names)


async def test_backend_without_ref_creates_a_fresh_sandbox_with_capability_options(fake_daytona: FakeDaytona) -> None:
    capability = DaytonaSandbox[None](
        snapshot='py313',
        idle_timeout=1800,
        allow_internet_access=False,
        working_dir='/work',
        env={'A': 'b'},
        secrets={'GH_TOKEN': 'github'},
    )
    provider: SandboxProvider = capability
    assert isinstance(provider, SupportsSandboxStatus)
    assert isinstance(provider, SupportsSandboxSleep)
    backend = capability.backend()
    assert backend.ref is None
    assert not fake_daytona.create_params

    await backend.get_sandbox()
    try:
        assert backend.ref == WorkspaceRef(provider='daytona', id='sb-1')
        assert fake_daytona.create_params[0].snapshot == 'py313'
        assert fake_daytona.create_params[0].auto_stop_interval == 30
        assert fake_daytona.create_params[0].network_block_all is True
        assert fake_daytona.create_params[0].env_vars == {'A': 'b'}
        assert fake_daytona.create_params[0].secrets == {'GH_TOKEN': 'github'}
    finally:
        await backend.aclose()
    assert fake_daytona.closed_clients == 1


@pytest.mark.parametrize(
    ('sdk_state', 'expected'),
    [
        (daytona.SandboxState.STARTED, 'running'),
        (daytona.SandboxState.STARTING, 'starting'),
        (daytona.SandboxState.RESTORING, 'starting'),
        (daytona.SandboxState.STOPPING, 'stopping'),
        (daytona.SandboxState.ARCHIVING, 'stopping'),
        (daytona.SandboxState.STOPPED, 'stopped'),
        (daytona.SandboxState.ARCHIVED, 'stopped'),
        (daytona.SandboxState.PAUSED, 'stopped'),
        (daytona.SandboxState.DESTROYING, 'deleting'),
        (daytona.SandboxState.DESTROYED, 'ended'),
        (daytona.SandboxState.BUILD_FAILED, 'ended'),
        (daytona.SandboxState.ERROR, 'unknown'),
        (daytona.SandboxState.RESIZING, 'unknown'),
        (None, 'unknown'),
    ],
)
async def test_status_reads_state_without_waking(
    fake_daytona: FakeDaytona, sdk_state: daytona.SandboxState | None, expected: str
) -> None:
    sandbox = fake_daytona.sandbox('sb-1')
    sandbox.state = sdk_state
    ref = WorkspaceRef(provider='daytona', id=sandbox.id)

    assert await DaytonaSandbox().status(ref) == expected
    assert sandbox.start_calls == []
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (1, 1)


async def test_status_missing_and_error_classification(fake_daytona: FakeDaytona) -> None:
    provider = DaytonaSandbox()
    missing = WorkspaceRef(provider='daytona', id='missing-1')
    assert await provider.status(missing) == 'missing'

    fake_daytona.get_error = daytona.DaytonaAuthenticationError('bad key', status_code=401)
    with pytest.raises(WorkspaceAccessError):
        await provider.status(missing)
    fake_daytona.get_error = daytona.DaytonaForbiddenError('forbidden', status_code=403)
    with pytest.raises(WorkspaceAccessError):
        await provider.status(missing)
    fake_daytona.get_error = daytona.DaytonaError('bad gateway', status_code=502)
    with pytest.raises(daytona.DaytonaError, match='bad gateway'):
        await provider.status(missing)
    fake_daytona.get_error = None

    with pytest.raises(ValueError, match="expected 'daytona'"):
        await provider.status(WorkspaceRef(provider='other', id='x'))
    with pytest.raises(ValueError, match='cannot be empty'):
        await provider.status(WorkspaceRef(provider='daytona', id=' '))


async def test_sleep_and_wake_lifecycle_and_errors(fake_daytona: FakeDaytona) -> None:
    provider = DaytonaSandbox[None](client=daytona.AsyncDaytona())
    sandbox = fake_daytona.sandbox('sb-1')
    ref = WorkspaceRef(provider='daytona', id=sandbox.id)

    # Already running wake succeeds quietly.
    await provider.wake(ref)
    assert sandbox.state == daytona.SandboxState.STARTED

    # Sleep stops a running sandbox, and is idempotent when already stopped or stopping.
    await provider.sleep(ref)
    assert sandbox.state == daytona.SandboxState.STOPPED
    assert len(sandbox.stop_calls) == 1
    await provider.sleep(ref)
    assert len(sandbox.stop_calls) == 1
    for stopping_state in (
        daytona.SandboxState.STOPPING,
        daytona.SandboxState.ARCHIVING,
        daytona.SandboxState.PAUSING,
    ):
        sandbox.state = stopping_state
        await provider.sleep(ref)
    assert len(sandbox.stop_calls) == 1
    sandbox.state = daytona.SandboxState.STOPPED

    # Wake starts a stopped sandbox.
    starts_before = len(sandbox.start_calls)
    await provider.wake(ref)
    assert sandbox.state == daytona.SandboxState.STARTED
    assert len(sandbox.start_calls) == starts_before + 1

    # Missing or deleting sandboxes raise WorkspaceGoneError.
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(WorkspaceRef(provider='daytona', id='missing'))
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(WorkspaceRef(provider='daytona', id='missing'))

    await provider.destroy(ref)
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(ref)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(ref)

    # BUILD_FAILED is terminal and raises WorkspaceGoneError on sleep, wake, and attach.
    failed = fake_daytona.sandbox('sb-failed')
    failed.state = daytona.SandboxState.BUILD_FAILED
    failed_ref = WorkspaceRef(provider='daytona', id=failed.id)
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(failed_ref)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(failed_ref)

    # Ephemeral sandboxes (auto_delete_interval=0) refuse sleep because stop() would delete them.
    ephemeral = fake_daytona.sandbox('sb-ephemeral')
    ephemeral.auto_delete_interval = 0
    with pytest.raises(WorkspaceError, match='ephemeral'):
        await provider.sleep(WorkspaceRef(provider='daytona', id=ephemeral.id))
    assert ephemeral.stop_calls == []

    # TOCTOU: deleted between get() and stop()/start() raises WorkspaceGoneError.
    raced = fake_daytona.sandbox('sb-raced')
    raced_ref = WorkspaceRef(provider='daytona', id=raced.id)
    raced.stop_error = daytona.DaytonaNotFoundError('gone mid-stop', status_code=404)
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(raced_ref)
    raced.stop_error = None
    raced.state = daytona.SandboxState.STOPPED
    raced.start_error = daytona.DaytonaNotFoundError('gone mid-start', status_code=404)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(raced_ref)

    # Transient stop/start errors propagate and close a temporary owned client.
    raced.start_error = daytona.DaytonaError('502', status_code=502)
    with pytest.raises(daytona.DaytonaError, match='502'):
        await DaytonaSandbox().wake(raced_ref)
    assert (fake_daytona.opened_clients, fake_daytona.closed_clients) == (2, 1)

    # Supplied client was never closed.
    assert fake_daytona.opened_clients - fake_daytona.closed_clients == 1
