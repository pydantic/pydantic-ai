"""Public boxd workspace capability tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import anyio
import boxd
import pytest

from pydantic_ai import Agent
from pydantic_ai.agent.spec import AgentSpec
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import (
    WorkspaceAccessError,
    WorkspaceError,
    WorkspaceGoneError,
    WorkspaceRef,
    WorkspaceUnavailableError,
)
from pydantic_ai_harness import SandboxProvider, SupportsSandboxSleep, SupportsSandboxStatus
from pydantic_ai_harness.boxd_sandbox import BoxdSandbox, BoxdSandboxBackend
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.shell import Shell

from .._tool_calls import call_tools
from .fake_boxd import FakeBoxd, wait_until_gone

pytestmark = [
    pytest.mark.anyio(backends=['asyncio']),
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
]


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


async def _touch(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_bytes('note', b'kept')
    return 'ok'


def test_capability_repr_hides_command_environment() -> None:
    assert 'secret-sentinel' not in repr(BoxdSandbox(env={'TOKEN': 'secret-sentinel'}))


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.BoxdSandbox is BoxdSandbox
    assert pydantic_ai_harness.BoxdSandboxBackend is BoxdSandboxBackend
    assert {'BoxdSandbox', 'BoxdSandboxBackend'} <= set(pydantic_ai_harness.__all__)


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'working_dir': 'repo'}, 'working_dir must be an absolute POSIX path'),
        ({'idle_timeout': -1}, 'idle_timeout must be an integer of at least 0'),
        ({'idle_timeout': True}, 'idle_timeout must be an integer of at least 0'),
        ({'vcpu': 3}, r'^vcpu must be 1, 2, 4, 8 or None, got 3\.$'),
        ({'vcpu': True}, r'^vcpu must be 1, 2, 4, 8 or None, got True\.$'),
        ({'vcpu': '2'}, r"^vcpu must be 1, 2, 4, 8 or None, got '2'\.$"),
        ({'snapshot': 'golden', 'vcpu': 2}, r'^`snapshot` keeps the size it was saved at, so it cannot be combined'),
        ({'defer_loading': True, 'id': 'machine'}, 'does not support `defer_loading=True`'),
        ({'secrets': 'GH_TOKEN'}, r"^`secrets` takes a list of secret names, such as \['GH_TOKEN'\], not a string\.$"),
    ],
)
def test_invalid_settings_fail_at_construction(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(UserError, match=message):
        BoxdSandbox(**settings)


@pytest.mark.parametrize(
    ('env', 'error'), [({'PORT': 3000}, TypeError), ({'': 'empty'}, ValueError), ({'A': 'nul\0'}, ValueError)]
)
def test_invalid_env_fails_at_construction(env: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error, match='env'):
        BoxdSandbox(env=env)  # pyright: ignore[reportArgumentType]


async def test_capability_is_lazy_and_forwards_options(host: FakeBoxd, tmp_path: Path) -> None:
    directory = str(tmp_path.resolve() / 'work')
    capability = BoxdSandbox[None](org='acme', vcpu=2, idle_timeout=300, working_dir=directory, env={'A': 'b'})
    backend = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(backend, BoxdSandboxBackend)
    assert not host.create_names
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    assert host.only.create_kwargs == {
        'org': 'acme',
        'from_snapshot': None,
        'isolated': True,
        'vcpu': 2,
        'auto_suspend_timeout': 300,
        'spec': None,
    }
    assert await backend.working_dir() == directory


async def test_capability_forwards_secrets_to_the_machine_spec(host: FakeBoxd) -> None:
    capability = BoxdSandbox[None](secrets=['GH_TOKEN'])
    backend = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(backend, BoxdSandboxBackend)
    await backend.run(['true'])
    assert host.only.create_kwargs['spec'] == {'version': 1, 'isolated': True, 'secrets': ['GH_TOKEN']}


async def test_a_foreign_ref_is_declined() -> None:
    assert BoxdSandbox[None]().get_workspace(_ctx(), ref=WorkspaceRef(provider='daytona', id='x')) is None


async def test_backend_for_a_ref_attaches_with_the_capability_settings(host: FakeBoxd, tmp_path: Path) -> None:
    machine = host.add()
    capability = BoxdSandbox[None](working_dir=str(tmp_path.resolve()), env={'A': 'b'})
    backend = capability.backend(WorkspaceRef(provider='boxd', id=machine.id))
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    assert not host.create_names
    await backend.aclose()


async def test_an_agent_that_never_uses_the_workspace_creates_nothing(fake_boxd: FakeBoxd) -> None:
    result = await Agent(TestModel(custom_output_text='done'), capabilities=[BoxdSandbox()]).run('hello')
    assert result.output == 'done'
    assert not fake_boxd.create_names and not fake_boxd.clients


async def test_the_run_closes_the_client_it_opened_and_the_result_workspace_reopens(host: FakeBoxd) -> None:
    agent = Agent(TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[BoxdSandbox()])
    result = await agent.run('go')
    assert result.workspace.ref == WorkspaceRef(provider='boxd', id=host.only.id)
    # The run keeps one client across its operations and closes it at the end.
    assert [client.closed for client in host.clients] == [True]

    # After the run nothing would close the backend, so each operation closes its own client.
    assert await result.workspace.read_bytes('note') == b'kept'
    assert len(host.clients) > 1 and all(client.closed for client in host.clients)
    assert len(host.create_names) == 1


async def test_a_backend_used_outside_a_run_closes_its_client_after_each_operation(host: FakeBoxd) -> None:
    # What a Temporal activity does: rebuild the backend from the ref, use it, and drop it.
    backend = BoxdSandbox[None]().get_workspace(_ctx(), ref=None)
    assert isinstance(backend, BoxdSandboxBackend)
    await backend.run(['touch', 'note'])
    assert [client.closed for client in host.clients] == [True]

    attached = BoxdSandbox[None]().get_workspace(_ctx(), ref=backend.ref)
    assert isinstance(attached, BoxdSandboxBackend)
    # Concurrent operations share one client, closed once the last of them ends.
    first, second = await asyncio.gather(attached.run(['test', '-f', 'note']), attached.working_dir())
    assert (first.exit_code, second) == (0, str(host.host_root))
    assert [client.closed for client in host.clients] == [True, True]


@pytest.mark.parametrize('supplied', ['client', 'workspace'])
async def test_the_run_leaves_a_supplied_client_or_workspace_open(host: FakeBoxd, supplied: str) -> None:
    capability = BoxdSandbox[None](client=boxd.AsyncBoxd()) if supplied == 'client' else BoxdSandbox[None]()
    workspace = BoxdSandboxBackend() if supplied == 'workspace' else None
    agent = Agent(TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[capability])
    await agent.run('go', workspace=workspace)
    assert [client.closed for client in host.clients] == [False]


async def test_a_child_run_leaves_the_parent_runs_client_open(host: FakeBoxd) -> None:
    child = Agent(TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[BoxdSandbox()])
    closed_after_child: list[list[bool]] = []

    async def delegate(ctx: RunContext[None]) -> str:
        await child.run('go', workspace=ctx.workspace)
        closed_after_child.append([client.closed for client in host.clients])
        return 'ok'

    parent = Agent(
        TestModel(call_tools=['_touch', 'delegate']),
        deps_type=type(None),
        tools=[_touch, delegate],
        capabilities=[BoxdSandbox()],
    )
    await parent.run('go')
    assert closed_after_child == [[False]]
    assert [client.closed for client in host.clients] == [True]


async def test_a_cancelled_run_stops_its_command_and_closes_its_client(host: FakeBoxd, tmp_path: Path) -> None:
    async def long_command(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['sh', '-c', 'echo $$ > pid; exec sleep 30'])).stdout

    agent = Agent(
        TestModel(call_tools=['long_command']), deps_type=type(None), tools=[long_command], capabilities=[BoxdSandbox()]
    )
    task = asyncio.create_task(agent.run('go'))
    with anyio.fail_after(10):
        while not (tmp_path / 'pid').exists() or not (tmp_path / 'pid').read_text():
            await asyncio.sleep(0.01)
    task.cancel()
    with anyio.fail_after(10), pytest.raises(asyncio.CancelledError):
        await task
    assert [client.closed for client in host.clients] == [True]
    await wait_until_gone(tmp_path / 'pid')


async def test_continuing_the_history_attaches_to_the_same_machine(host: FakeBoxd) -> None:
    agent = Agent(TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[BoxdSandbox()])
    first = await agent.run('touch')
    second = await agent.run('continue', message_history=first.all_messages())
    assert len(host.create_names) == 1
    assert second.workspace.ref == first.workspace.ref


async def test_history_in_a_boxd_machine_without_the_capability_names_it() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('ok')], workspace_ref=WorkspaceRef(provider='boxd', id='machine-1')),
    ]
    agent = Agent(TestModel(), capabilities=[Shell()])
    with pytest.raises(UserError, match=r'workspace `boxd:machine-1`.*\(such as `BoxdSandbox\(\)`\)'):
        await agent.run('again', message_history=history)


async def test_coder_works_in_the_machine(host: FakeBoxd, tmp_path: Path) -> None:
    results = await call_tools(
        [BoxdSandbox(), Coder()],
        [
            ('write_file', {'path': 'hello.sh', 'content': 'echo hi from the machine\n'}),
            ('shell', {'command': 'sh hello.sh'}),
        ],
    )
    assert 'hi from the machine' in results[1]
    assert (tmp_path / 'hello.sh').read_text() == 'echo hi from the machine\n'


async def test_fork_copies_a_machine_and_closes_the_client_it_opened(host: FakeBoxd) -> None:
    source = host.add()
    await BoxdSandbox[None]().fork(WorkspaceRef(provider='boxd', id=source.id))
    assert [client.closed for client in host.clients] == [True]


def test_agent_spec_schema_publishes_the_spec_expressible_fields() -> None:
    definitions = AgentSpec.model_json_schema_with_capabilities([BoxdSandbox])['$defs']
    assert sorted(definitions['spec_params_BoxdSandbox']['properties']) == [
        'authority',
        'defer_loading',
        'description',
        'desktop',
        'env',
        'id',
        'idle_timeout',
        'org',
        'path_authority',
        'secrets',
        'snapshot',
        'vcpu',
        'working_dir',
    ]


@pytest.mark.parametrize('size', [{'snapshot': 'base'}, {'vcpu': 2}])
def test_from_spec_forwards_the_spec_fields(size: dict[str, Any]) -> None:
    spec_fields: dict[str, Any] = {
        'id': 'sandbox',
        'description': 'a sandbox',
        'org': 'acme',
        'idle_timeout': 30,
        'working_dir': '/work',
        'env': {'FOO': 'bar'},
        'secrets': ['GH_TOKEN'],
        'desktop': (1280, 800),
        **size,
    }
    assert BoxdSandbox[None].from_spec(**spec_fields) == BoxdSandbox[None](**spec_fields)


async def test_backend_without_ref_creates_a_fresh_machine_with_capability_options(
    host: FakeBoxd, tmp_path: Path
) -> None:
    directory = str(tmp_path.resolve() / 'work')
    capability = BoxdSandbox[None](
        org='acme', vcpu=2, idle_timeout=300, working_dir=directory, env={'A': 'b'}, secrets=['GH_TOKEN']
    )
    provider: SandboxProvider = capability
    assert isinstance(provider, SupportsSandboxStatus)
    assert isinstance(provider, SupportsSandboxSleep)
    backend = capability.backend()
    assert backend.ref is None
    assert not host.create_names

    try:
        assert await backend.working_dir() == directory
        assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
        assert backend.ref == WorkspaceRef(provider='boxd', id=host.only.id)
        assert host.only.create_kwargs == {
            'org': 'acme',
            'from_snapshot': None,
            'isolated': False,
            'vcpu': None,
            'auto_suspend_timeout': 300,
            'spec': {'version': 1, 'isolated': True, 'size': '2x8', 'secrets': ['GH_TOKEN']},
        }
    finally:
        await backend.aclose()
    assert [client.closed for client in host.clients] == [True]


@pytest.mark.parametrize(
    ('boxd_status', 'expected'),
    [
        ('pending', 'starting'),
        ('starting', 'starting'),
        ('running', 'running'),
        ('suspended', 'stopped'),
        ('hibernated', 'stopped'),
        ('stopped', 'stopped'),
        ('failed', 'ended'),
        ('migrating', 'unknown'),
    ],
)
async def test_status_reads_state_without_waking(fake_boxd: FakeBoxd, boxd_status: str, expected: str) -> None:
    machine = fake_boxd.add(status=boxd_status)
    ref = WorkspaceRef(provider='boxd', id=machine.id)

    assert await BoxdSandbox[None]().status(ref) == expected
    assert (machine.starts, machine.resumes, machine.wakes, fake_boxd.exec_commands) == (0, 0, 0, [])
    assert [client.closed for client in fake_boxd.clients] == [True]


async def test_status_missing_refuses_unisolated_and_maps_errors(
    fake_boxd: FakeBoxd, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = BoxdSandbox[None]()
    assert await provider.status(WorkspaceRef(provider='boxd', id='missing')) == 'missing'

    # A destroyed machine raises NotFoundError on get() -> 'missing'; if boxd returns a
    # 'destroyed' record before teardown completes, status reports 'ended' and sleep/wake
    # raise WorkspaceGoneError.
    machine = fake_boxd.add(status='destroyed')
    ref = WorkspaceRef(provider='boxd', id=machine.id)
    assert await provider.status(ref) == 'missing'

    client = boxd.AsyncBoxd()
    destroyed_record = machine.record('destroyed')

    async def _get_destroyed(machine_id: str) -> boxd.Machine:
        assert machine_id == machine.id
        return destroyed_record

    monkeypatch.setattr(client.machines, 'get', _get_destroyed)
    direct = BoxdSandbox[None](client=client)
    assert await direct.status(ref) == 'ended'
    with pytest.raises(WorkspaceGoneError):
        await direct.sleep(ref)
    with pytest.raises(WorkspaceGoneError):
        await direct.wake(ref)

    unisolated = fake_boxd.add(isolated=False)
    with pytest.raises(ValueError, match='is not isolated, so BoxdSandbox does not inspect it'):
        await provider.status(WorkspaceRef(provider='boxd', id=unisolated.id))

    fake_boxd.reject_credentials = True
    with pytest.raises(WorkspaceAccessError):
        await provider.status(WorkspaceRef(provider='boxd', id='missing'))
    fake_boxd.reject_credentials = False

    fake_boxd.get_errors.append(boxd.APIConnectionError('offline'))
    with pytest.raises(boxd.APIConnectionError, match='offline'):
        await provider.status(WorkspaceRef(provider='boxd', id='missing'))

    with pytest.raises(ValueError, match="expected 'boxd'"):
        await provider.status(WorkspaceRef(provider='other', id='x'))
    with pytest.raises(ValueError, match='cannot be empty'):
        await provider.status(WorkspaceRef(provider='boxd', id=' '))


async def test_sleep_and_wake_lifecycle_and_errors(fake_boxd: FakeBoxd) -> None:
    provider = BoxdSandbox[None](client=boxd.AsyncBoxd())
    client = fake_boxd.clients[-1]
    machine = fake_boxd.add(status='running')
    ref = WorkspaceRef(provider='boxd', id=machine.id)

    # Already running or booting toward running is a no-op.
    for active_status in ('running', 'pending', 'starting'):
        machine.status = active_status
        await provider.wake(ref)
    assert (machine.starts, machine.resumes, machine.wakes) == (0, 0, 0)
    machine.status = 'running'

    # Sleep hibernates to disk and is idempotent when already hibernated, suspended, or stopped.
    await provider.sleep(ref)
    assert machine.status == 'hibernated'
    assert machine.hibernates == 1
    await provider.sleep(ref)
    assert machine.hibernates == 1

    # Wake dispatches by current state: hibernated -> wake, suspended -> resume, stopped -> start.
    await provider.wake(ref)
    assert machine.status == 'running' and machine.wakes == 1

    machine.status = 'suspended'
    await provider.sleep(ref)
    assert machine.hibernates == 1
    await provider.wake(ref)
    assert machine.status == 'running' and machine.resumes == 1

    machine.status = 'stopped'
    await provider.sleep(ref)
    assert machine.hibernates == 1
    await provider.wake(ref)
    assert machine.status == 'running' and machine.starts == 1

    # Transitional states cannot be woken.
    machine.status = 'migrating'
    with pytest.raises(WorkspaceError, match="cannot be woken while its state is 'migrating'"):
        await provider.wake(ref)

    # Unisolated or named-network machines are refused.
    unisolated = fake_boxd.add(isolated=False)
    unisolated_ref = WorkspaceRef(provider='boxd', id=unisolated.id)
    with pytest.raises(ValueError, match='does not hibernate it'):
        await provider.sleep(unisolated_ref)
    with pytest.raises(ValueError, match='does not wake it'):
        await provider.wake(unisolated_ref)

    networked = fake_boxd.add(status='stopped', networks=['prod-net'])
    with pytest.raises(WorkspaceUnavailableError, match='is on the boxd networks prod-net'):
        await provider.wake(WorkspaceRef(provider='boxd', id=networked.id))
    assert networked.starts == 0

    # TOCTOU: deleted between get() and hibernate()/resume()/wake() raises WorkspaceGoneError.
    not_found = boxd.NotFoundError('gone mid-call', code='not_found', grpc_code=5)
    machine.status = 'running'
    fake_boxd.hibernate_errors.append(not_found)
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(ref)

    machine.status = 'suspended'
    fake_boxd.resume_errors.append(not_found)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(ref)

    machine.status = 'hibernated'
    fake_boxd.wake_errors.append(not_found)
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(ref)

    # Owned temporary client closes when hibernate raises a transient error.
    machine.status = 'running'
    fake_boxd.hibernate_errors.append(boxd.APIConnectionError('offline'))
    with pytest.raises(boxd.APIConnectionError, match='offline'):
        await BoxdSandbox[None]().sleep(ref)
    assert fake_boxd.clients[-1].closed

    # Missing, failed, and destroyed machines raise WorkspaceGoneError.
    with pytest.raises(WorkspaceGoneError):
        await provider.sleep(WorkspaceRef(provider='boxd', id='missing'))
    with pytest.raises(WorkspaceGoneError):
        await provider.wake(WorkspaceRef(provider='boxd', id='missing'))

    for terminal_status in ('failed', 'destroyed'):
        machine.status = terminal_status
        with pytest.raises(WorkspaceGoneError):
            await provider.sleep(ref)
        with pytest.raises(WorkspaceGoneError):
            await provider.wake(ref)

    # Rejected credentials raise WorkspaceAccessError, including during create().
    fake_boxd.reject_credentials = True
    with pytest.raises(WorkspaceAccessError):
        await provider.sleep(ref)
    with pytest.raises(WorkspaceAccessError):
        await provider.wake(ref)
    with pytest.raises(WorkspaceAccessError):
        await provider.destroy(ref)
    with pytest.raises(WorkspaceAccessError):
        await provider.backend().working_dir()

    assert not client.closed
