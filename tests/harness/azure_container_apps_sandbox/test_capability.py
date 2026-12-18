"""Public `AzureContainerAppsSandbox` capability tests, over the fake SDK."""

from __future__ import annotations

import os
from typing import Any

import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import WorkspaceRef, WorkspaceUnavailableError
from pydantic_ai_harness._workspace import innermost_backend
from pydantic_ai_harness.azure_container_apps_sandbox import AzureContainerAppsSandbox, AzureContainerAppsSandboxBackend

from .fake_azure import FakeAzure, authentication_error

pytestmark = [
    pytest.mark.anyio(backends=['asyncio']),
    pytest.mark.skipif(os.name != 'posix', reason='the fake runs commands on a POSIX host'),
]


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
    ('arguments', 'message'),
    [
        ({'working_dir': 'relative'}, 'working_dir'),
        ({'disk': 'ubuntu', 'disk_id': 'image-1'}, 'at most one'),
        ({'auto_suspend_seconds': 0}, 'auto_suspend_seconds'),
        ({'auto_suspend_mode': 'Hibernate'}, 'auto_suspend_mode'),
        ({'env': {'A=B': 'x'}}, '`env`'),
        ({'path_authority': {'~/repo': 'none'}}, 'path_authority'),
        ({'defer_loading': True}, 'defer_loading'),
    ],
)
def test_bad_arguments_fail_where_they_are_written(arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(UserError, match=message):
        AzureContainerAppsSandbox(**arguments)


def test_from_spec_builds_the_same_capability() -> None:
    arguments: dict[str, Any] = {
        'disk_id': 'image-1',
        'cpu': '2000m',
        'memory': '4096Mi',
        'auto_suspend_seconds': 600,
        'auto_suspend_mode': 'Disk',
        'working_dir': '/work',
        'env': {'A': 'b'},
        'authority': 'user',
    }
    assert AzureContainerAppsSandbox.from_spec(**arguments) == AzureContainerAppsSandbox(**arguments)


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
    assert [group.closed for group in fake_azure.groups] == [True]
    assert [credential.closed for credential in fake_azure.credentials] == [True]

    # After the run nothing would close the backend, so each operation closes its own client.
    assert await result.workspace.read_bytes('note') == b'kept'
    assert len(fake_azure.groups) > 1 and all(group.closed for group in fake_azure.groups)
    assert fake_azure.deleted == []


async def test_a_sandbox_client_fetched_after_the_run_works_until_aclose(fake_azure: FakeAzure) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox()],
    )
    result = await agent.run('go')
    backend = innermost_backend(result.workspace)
    assert isinstance(backend, AzureContainerAppsSandboxBackend)
    sandbox = await backend.get_sandbox()
    assert not fake_azure.groups[-1].closed
    assert await sandbox.read_file(f'{fake_azure.root}/note') == b'kept'
    await backend.aclose()
    assert all(group.closed for group in fake_azure.groups)
    # Released by `aclose()`: a later operation closes its own client again.
    await backend.run(['true'])
    assert all(group.closed for group in fake_azure.groups)


async def test_the_run_leaves_a_supplied_client_open(fake_azure: FakeAzure) -> None:
    group = fake_azure.group()
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[AzureContainerAppsSandbox(client=group)],
    )
    await agent.run('go')
    assert not group.closed and fake_azure.groups == [group]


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
        await AzureContainerAppsSandbox[None]().destroy(_ref(sandbox_id))
        assert fake_azure.deleted == [sandbox_id] and fake_azure.sandboxes == {}
        assert [group.closed for group in fake_azure.groups] == [True]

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
