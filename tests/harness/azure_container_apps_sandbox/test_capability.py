"""Public `AzureContainerAppsSandbox` capability tests, over the fake SDK."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import PydanticAIDeprecationWarning, UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import AuthorityWorkspace, WorkspaceRef, WorkspaceUnavailableError
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .fake_azure import FakeAzure, FakeGroupClient, authentication_error

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='the fake runs commands on a POSIX host')


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def _ref(sandbox_id: str) -> WorkspaceRef:
    return WorkspaceRef(provider='azure-container-apps', id=sandbox_id)


async def _touch(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_bytes('note', b'kept')
    return 'ok'


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.AzureContainerAppsSandbox is AzureContainerAppsSandbox
    assert pydantic_ai_harness.AzureContainerAppsSandboxBackend is AzureContainerAppsSandboxBackend


def test_repr_hides_the_command_environment() -> None:
    assert 'secret-sentinel' not in repr(AzureContainerAppsSandbox(env={'TOKEN': 'secret-sentinel'}))


@pytest.mark.parametrize(
    ('build', 'message'),
    [
        (lambda: AzureContainerAppsSandbox(working_dir='relative'), 'working_dir'),
        (lambda: AzureContainerAppsSandbox(disk=''), 'disk'),
        (lambda: AzureContainerAppsSandbox(disk_id=' '), 'disk_id'),
        (lambda: AzureContainerAppsSandbox(snapshot_id=''), 'snapshot_id'),
        (lambda: AzureContainerAppsSandbox(cpu=''), 'cpu'),
        (lambda: AzureContainerAppsSandbox(memory=' '), 'memory'),
        (lambda: AzureContainerAppsSandbox(disk='ubuntu', disk_id='image-1'), 'at most one'),
        (lambda: AzureContainerAppsSandbox(snapshot_id='snap-1', cpu='2000m'), 'Cannot combine `snapshot_id`'),
        (lambda: AzureContainerAppsSandbox(snapshot_id='snap-1', idle_timeout=600), 'Cannot combine `snapshot_id`'),
        (lambda: AzureContainerAppsSandbox(idle_timeout=0), 'idle_timeout'),
        (
            lambda: AzureContainerAppsSandbox(auto_suspend_mode='Hibernate'),  # pyright: ignore[reportArgumentType]
            'auto_suspend_mode',
        ),
        (lambda: AzureContainerAppsSandbox(env={'A=B': 'x'}), 'env'),
        (lambda: AzureContainerAppsSandbox(authority={'~/repo': 'none'}), 'authority'),
        (lambda: AzureContainerAppsSandbox(defer_loading=True), 'defer_loading'),
    ],
)
def test_bad_arguments_fail_where_they_are_written(build: Callable[[], object], message: str) -> None:
    with pytest.raises(UserError, match=message):
        build()


def test_authority_mapping_and_deprecated_path_authority() -> None:
    cap = AzureContainerAppsSandbox[None](authority={'.': 'none', '/work/own': 'operator'})
    ws = cap.get_workspace(_ctx(), ref=None)
    assert isinstance(ws, AuthorityWorkspace)
    assert ws.durable_policy() == ('none', {'/work/own': 'operator'})

    with pytest.warns(PydanticAIDeprecationWarning, match='path_authority'):
        legacy = AzureContainerAppsSandbox[None](authority='none', path_authority={'/work/own': 'operator'})
    ws_legacy = legacy.get_workspace(_ctx(), ref=None)
    assert isinstance(ws_legacy, AuthorityWorkspace)
    assert ws_legacy.durable_policy() == ('none', {'/work/own': 'operator'})


def test_from_spec_builds_the_same_capability() -> None:
    assert AzureContainerAppsSandbox.from_spec(
        disk_id='image-1',
        cpu='2000m',
        memory='4096Mi',
        idle_timeout=600,
        auto_suspend_mode='Disk',
        working_dir='/work',
        env={'A': 'b'},
        authority='user',
    ) == AzureContainerAppsSandbox(
        disk_id='image-1',
        cpu='2000m',
        memory='4096Mi',
        idle_timeout=600,
        auto_suspend_mode='Disk',
        working_dir='/work',
        env={'A': 'b'},
        authority='user',
    )


def test_a_ref_from_another_provider_is_not_supplied() -> None:
    capability = AzureContainerAppsSandbox[None]()
    assert capability.get_workspace(_ctx(), ref=WorkspaceRef(provider='e2b', id='x')) is None
    assert isinstance(capability.get_workspace(_ctx(), ref=_ref('sbx-1')), AzureContainerAppsSandboxBackend)


async def test_the_run_closes_the_client_it_opened_and_keeps_the_sandbox(fake_azure: FakeAzure) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox()],
    )
    result = await agent.run('go')
    [sandbox_id] = fake_azure.sandboxes
    assert result.workspace.ref == _ref(sandbox_id)
    assert [group.close_calls for group in fake_azure.groups] == [1]
    assert [credential.close_calls for credential in fake_azure.credentials] == [1]

    # After the run nothing would close the backend, so each operation closes its own client.
    assert await result.workspace.read_bytes('note') == b'kept'
    assert len(fake_azure.groups) > 1 and all(group.closed for group in fake_azure.groups)
    assert fake_azure.deleted == []

    # A post-run call that fails validation before opening a client still exits cleanly.
    with pytest.raises(ValueError, match='NUL'):
        await result.workspace.run('echo \x00', shell=True)

    # Calling get_sandbox() on a post-run backend with an owned client fails fast instead of returning a closed client.
    backend = result.workspace.backend
    assert isinstance(backend, AzureContainerAppsSandboxBackend)
    with pytest.raises(UserError, match='Cannot return a live `SandboxClient`'):
        await backend.get_sandbox()


async def test_the_run_leaves_a_supplied_client_open(fake_azure: FakeAzure) -> None:
    group = fake_azure.group()
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox(client=group)],
    )
    result = await agent.run('go')
    assert not group.closed and fake_azure.groups == [group]
    assert await result.workspace.read_bytes('note') == b'kept'
    assert not group.closed


async def test_per_run_client_callable_closes_its_client_and_refuses_contextless_methods(fake_azure: FakeAzure) -> None:
    seen_deps: list[str] = []

    def make_client(ctx: RunContext[str]) -> FakeGroupClient:
        seen_deps.append(ctx.deps)
        return fake_azure.group()

    async def touch_for_tenant(ctx: RunContext[str]) -> str:
        await ctx.workspace.write_bytes('note', ctx.deps.encode())
        return 'ok'

    capability = AzureContainerAppsSandbox[str](client=make_client)
    agent = Agent(
        TestModel(call_tools=['touch_for_tenant']),
        deps_type=str,
        tools=[touch_for_tenant],
        capabilities=[capability],
    )
    result = await agent.run('go', deps='tenant-a')
    second = await agent.run('go', deps='tenant-a')
    assert seen_deps == ['tenant-a', 'tenant-a']
    assert len(fake_azure.groups) == 2 and fake_azure.groups[0] is not fake_azure.groups[1]
    assert [group.close_calls for group in fake_azure.groups] == [1, 1]
    assert second.workspace.ref is not None
    assert fake_azure.credentials == []
    # Post-run workspace operations build and close a fresh per-operation client via the captured factory.
    assert await result.workspace.read_bytes('note') == b'tenant-a'
    assert len(fake_azure.groups) > 2 and all(group.close_calls == 1 for group in fake_azure.groups)

    # `backend()` and `destroy()` have no RunContext, so they fail fast when `client` is a callable.
    assert result.workspace.ref is not None
    with pytest.raises(UserError, match='per-run `client` callable'):
        capability.backend(result.workspace.ref)
    with pytest.raises(UserError, match='per-run `client` callable'):
        await capability.destroy(result.workspace.ref)

    # Returning `None` or a non-`SandboxGroupClient` fails closed with `UserError`.
    bad_capability = AzureContainerAppsSandbox[None](client=lambda _ctx: None)  # pyright: ignore[reportArgumentType]
    bad_agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[bad_capability],
    )
    with pytest.raises(UserError, match="must return an async `SandboxGroupClient`, got 'NoneType'"):
        await bad_agent.run('go')


async def test_per_run_client_callable_isolates_concurrent_tenants(tmp_path: Path) -> None:
    tenants = {name: FakeAzure(root=(tmp_path / name).resolve()) for name in ('tenant-a', 'tenant-b', 'tenant-c')}
    for fake in tenants.values():
        fake.root.mkdir()

    async def build_client(ctx: RunContext[str]) -> FakeGroupClient:
        await asyncio.sleep(0)
        return tenants[ctx.deps].group()

    async def write_and_read(ctx: RunContext[str]) -> str:
        await ctx.workspace.write_bytes('whoami', ctx.deps.encode())
        return (await ctx.workspace.read_bytes('whoami')).decode()

    agent = Agent(
        TestModel(call_tools=['write_and_read']),
        deps_type=str,
        tools=[write_and_read],
        capabilities=[AzureContainerAppsSandbox[str](client=build_client)],
    )
    results = await asyncio.gather(*(agent.run('go', deps=name) for name in tenants))
    for name, result in zip(tenants, results, strict=True):
        fake = tenants[name]
        assert result.workspace.ref is not None
        assert list(fake.sandboxes) == [result.workspace.ref.id]
        assert (fake.root / 'whoami').read_bytes() == name.encode()
        assert [group.close_calls for group in fake.groups] == [1]


async def test_the_run_leaves_a_backend_passed_as_workspace_open(fake_azure: FakeAzure) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox()],
    )
    backend = AzureContainerAppsSandboxBackend()
    await backend.get_sandbox()
    await agent.run('go', workspace=backend)
    assert [group.closed for group in fake_azure.groups] == [False]
    await backend.aclose()
    assert [group.closed for group in fake_azure.groups] == [True]


async def test_continuing_the_history_attaches_to_the_same_sandbox(fake_azure: FakeAzure) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox()],
    )
    first = await agent.run('touch')
    second = await agent.run('continue', message_history=first.all_messages())
    assert len(fake_azure.sandboxes) == 1
    assert second.workspace.ref == first.workspace.ref


async def test_backend_attaches_to_a_sandbox(fake_azure: FakeAzure) -> None:
    sandbox_id = fake_azure.add('Suspended')
    backend = AzureContainerAppsSandbox[None]().backend(_ref(sandbox_id))
    assert (await backend.get_sandbox()).sandbox_id == sandbox_id
    assert fake_azure.sandboxes[sandbox_id].resumes == 1
    await backend.aclose()


class TestDestroy:
    async def test_deletes_without_resuming_and_closes_its_client(self, fake_azure: FakeAzure) -> None:
        sandbox_id = fake_azure.add('Suspended')
        state = fake_azure.sandboxes[sandbox_id]
        await AzureContainerAppsSandbox[None]().destroy(_ref(sandbox_id))
        assert state.resumes == 0
        assert fake_azure.deleted == [sandbox_id] and fake_azure.sandboxes == {}
        assert [group.close_calls for group in fake_azure.groups] == [1]

    async def test_a_gone_sandbox_returns_quietly(self, fake_azure: FakeAzure) -> None:
        group = fake_azure.group()
        await AzureContainerAppsSandbox[None](client=group).destroy(_ref('sbx-gone'))
        assert not group.closed

    async def test_rejected_credentials_are_unavailable(self, fake_azure: FakeAzure) -> None:
        fake_azure.fail('delete_sandbox', authentication_error())
        with pytest.raises(WorkspaceUnavailableError, match='Data Owner'):
            await AzureContainerAppsSandbox[None]().destroy(_ref('sbx-1'))

    async def test_a_ref_from_another_provider_is_refused(self) -> None:
        with pytest.raises(ValueError):
            await AzureContainerAppsSandbox[None]().destroy(WorkspaceRef(provider='e2b', id='x'))
