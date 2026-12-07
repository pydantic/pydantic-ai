"""Public InstaBox workspace capability tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import anyio
import instabox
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
from pydantic_ai.workspaces import AuthorityWorkspace, WorkspaceRef
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.instabox_sandbox import InstaboxSandbox, InstaboxSandboxBackend
from pydantic_ai_harness.shell import Shell

from .._tool_calls import call_tools
from .fake_instabox import FakeInstabox

pytestmark = [
    pytest.mark.skipif(os.name != 'posix', reason='needs a POSIX host'),
]


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


async def _touch(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_bytes('note', b'kept')
    return 'ok'


def test_capability_repr_hides_command_environment() -> None:
    assert 'secret-sentinel' not in repr(InstaboxSandbox(env={'TOKEN': 'secret-sentinel'}))


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.InstaboxSandbox is InstaboxSandbox
    assert pydantic_ai_harness.InstaboxSandboxBackend is InstaboxSandboxBackend
    assert {'InstaboxSandbox', 'InstaboxSandboxBackend'} <= set(pydantic_ai_harness.__all__)


@pytest.mark.parametrize(
    ('settings', 'message'),
    [
        ({'working_dir': 'repo'}, 'working_dir must be an absolute POSIX path'),
        ({'vcpus': 0}, 'vcpus must be an integer of at least 1'),
        ({'vcpus': True}, 'vcpus must be an integer of at least 1'),
        ({'mem_mib': 0}, 'mem_mib must be an integer of at least 1'),
        ({'persistent_disk_gib': 0}, 'persistent_disk_gib must be an integer of at least 1'),
        ({'auto_suspend_after_seconds': -1}, 'auto_suspend_after_seconds must be an integer of at least 0'),
        ({'delete_after_seconds': 0}, 'delete_after_seconds must be an integer of at least 1'),
        ({'template': 'agent-browser', 'snapshot_id': 'snap_1'}, 'pass either `template` or `snapshot_id`, not both'),
        ({'defer_loading': True, 'id': 'sandbox'}, 'does not support `defer_loading=True`'),
        ({'path_authority': {'~/secret': 'none'}}, 'not expanded'),
    ],
)
def test_invalid_settings_fail_at_construction(settings: dict[str, Any], message: str) -> None:
    with pytest.raises(UserError, match=message):
        InstaboxSandbox(**settings)


@pytest.mark.parametrize(
    ('kwargs', 'error'),
    [
        ({'env': {'PORT': 3000}}, TypeError),
        ({'env': {'': 'empty'}}, ValueError),
        ({'env': {'A': 'nul\0'}}, ValueError),
        ({'metadata': {'k': 123}}, TypeError),
    ],
)
def test_invalid_env_or_metadata_fails_at_construction(kwargs: dict[str, Any], error: type[Exception]) -> None:
    with pytest.raises(error):
        InstaboxSandbox(**kwargs)


async def test_capability_is_lazy_and_forwards_options(host: FakeInstabox, tmp_path: Path) -> None:
    directory = str(tmp_path.resolve() / 'work')
    capability = InstaboxSandbox[None](
        template='agent-browser',
        vcpus=2,
        mem_mib=4096,
        persistent_disk_gib=20,
        org_id='org_1',
        metadata={'team': 'growth'},
        auto_suspend_after_seconds=600,
        delete_after_seconds=7200,
        gpu='l4',
        working_dir=directory,
        env={'A': 'b'},
    )
    backend = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(backend, InstaboxSandboxBackend)
    assert not host.create_names
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    assert host.only.create_kwargs == {
        'template': 'agent-browser',
        'snapshot_id': None,
        'vcpus': 2,
        'mem_mib': 4096,
        'persistent_disk_gib': 20,
        'metadata': {'team': 'growth'},
        'org_id': 'org_1',
        'auto_suspend_after_seconds': 600,
        'delete_after_seconds': 7200,
        'gpu': 'l4',
    }
    assert await backend.working_dir() == directory


async def test_a_foreign_ref_is_declined() -> None:
    assert InstaboxSandbox[None]().get_workspace(_ctx(), ref=WorkspaceRef(provider='boxd', id='x')) is None


async def test_authority_wraps_workspace() -> None:
    capability = InstaboxSandbox[None](authority='none', path_authority={'/data/home/own': 'operator'})
    workspace = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(workspace, AuthorityWorkspace)
    assert workspace.durable_policy() == ('none', {'/data/home/own': 'operator'})


async def test_backend_for_a_ref_attaches_with_capability_settings(host: FakeInstabox, tmp_path: Path) -> None:
    machine = host.add()
    capability = InstaboxSandbox[None](working_dir=str(tmp_path.resolve()), env={'A': 'b'})
    backend = capability.backend(WorkspaceRef(provider='instabox', id=machine.id))
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    assert not host.create_names
    await backend.aclose()


async def test_destroy_checks_provider_and_deletes(host: FakeInstabox) -> None:
    machine = host.add()
    with pytest.raises(ValueError, match="expected 'instabox'"):
        await InstaboxSandbox[None]().destroy(WorkspaceRef(provider='boxd', id=machine.id))
    await InstaboxSandbox[None]().destroy(WorkspaceRef(provider='instabox', id=machine.id))
    assert machine.state == 'deleted'


async def test_an_agent_that_never_uses_the_workspace_creates_nothing(fake_instabox: FakeInstabox) -> None:
    result = await Agent(TestModel(custom_output_text='done'), capabilities=[InstaboxSandbox()]).run('hello')
    assert result.output == 'done'
    assert not fake_instabox.create_names and not fake_instabox.clients


async def test_the_run_closes_the_client_it_opened_and_the_result_workspace_reopens(host: FakeInstabox) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[InstaboxSandbox()],
    )
    result = await agent.run('go')
    assert result.workspace.ref == WorkspaceRef(provider='instabox', id=host.only.id)
    assert [client.closed for client in host.clients] == [True]

    # After the run ends, each operation opens and closes its own client.
    assert await result.workspace.read_bytes('note') == b'kept'
    assert len(host.clients) > 1 and all(client.closed for client in host.clients)
    assert len(host.create_names) == 1


async def test_a_backend_used_outside_a_run_closes_its_client_after_each_operation(host: FakeInstabox) -> None:
    backend = InstaboxSandbox[None]().get_workspace(_ctx(), ref=None)
    assert isinstance(backend, InstaboxSandboxBackend)
    await backend.run(['touch', 'note'])
    assert [client.closed for client in host.clients] == [True]

    attached = InstaboxSandbox[None]().get_workspace(_ctx(), ref=backend.ref)
    assert isinstance(attached, InstaboxSandboxBackend)
    first, second = await asyncio.gather(attached.run(['test', '-f', 'note']), attached.working_dir())
    assert (first.exit_code, second) == (0, str(host.host_root))
    assert [client.closed for client in host.clients] == [True, True]


@pytest.mark.parametrize('supplied', ['client', 'workspace'])
async def test_the_run_leaves_a_supplied_client_or_workspace_open(host: FakeInstabox, supplied: str) -> None:
    capability = InstaboxSandbox[None](client=instabox.Client()) if supplied == 'client' else InstaboxSandbox[None]()
    workspace = InstaboxSandboxBackend() if supplied == 'workspace' else None
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[capability],
    )
    await agent.run('go', workspace=workspace)
    assert [client.closed for client in host.clients] == [False]


async def test_a_child_run_leaves_the_parent_runs_client_open(host: FakeInstabox) -> None:
    child = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[InstaboxSandbox()],
    )
    closed_after_child: list[list[bool]] = []

    async def delegate(ctx: RunContext[None]) -> str:
        await child.run('go', workspace=ctx.workspace)
        closed_after_child.append([client.closed for client in host.clients])
        return 'ok'

    parent = Agent(
        TestModel(call_tools=['_touch', 'delegate']),
        deps_type=type(None),
        tools=[_touch, delegate],
        capabilities=[InstaboxSandbox()],
    )
    await parent.run('go')
    assert closed_after_child == [[False]]
    assert [client.closed for client in host.clients] == [True]


async def test_a_cancelled_run_stops_its_command_and_closes_its_client(host: FakeInstabox, tmp_path: Path) -> None:
    async def long_command(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['sh', '-c', 'echo $$ > pid; exec sleep 30'])).stdout

    agent = Agent(
        TestModel(call_tools=['long_command']),
        deps_type=type(None),
        tools=[long_command],
        capabilities=[InstaboxSandbox()],
    )
    task = asyncio.create_task(agent.run('go'))
    with anyio.fail_after(10):
        while not (tmp_path / 'pid').exists() or not (tmp_path / 'pid').read_text():
            await anyio.sleep(0.01)
    pid = int((tmp_path / 'pid').read_text().strip())
    task.cancel()
    with anyio.fail_after(10), pytest.raises(asyncio.CancelledError):
        await task
    assert [client.closed for client in host.clients] == [True]
    with anyio.fail_after(10):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            await anyio.sleep(0.01)


async def test_continuing_the_history_attaches_to_the_same_sandbox(host: FakeInstabox) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']),
        deps_type=type(None),
        tools=[_touch],
        capabilities=[InstaboxSandbox()],
    )
    first = await agent.run('touch')
    second = await agent.run('continue', message_history=first.all_messages())
    assert len(host.create_names) == 1
    assert second.workspace.ref == first.workspace.ref


async def test_history_in_an_instabox_sandbox_without_the_capability_names_it() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('ok')], workspace_ref=WorkspaceRef(provider='instabox', id='m_1')),
    ]
    agent = Agent(TestModel(), capabilities=[Shell()])
    with pytest.raises(UserError, match=r'workspace `instabox:m_1`.*\(such as `InstaboxSandbox\(\)`\)'):
        await agent.run('again', message_history=history)


async def test_coder_works_in_the_sandbox(host: FakeInstabox, tmp_path: Path) -> None:
    results = await call_tools(
        [InstaboxSandbox(), Coder()],
        [
            ('write_file', {'path': 'hello.sh', 'content': 'echo hi from instabox\n'}),
            ('shell', {'command': 'sh hello.sh'}),
        ],
    )
    assert 'hi from instabox' in results[1]
    assert (tmp_path / 'hello.sh').read_text() == 'echo hi from instabox\n'


def test_agent_spec_schema_publishes_the_spec_expressible_fields() -> None:
    definitions = AgentSpec.model_json_schema_with_capabilities([InstaboxSandbox])['$defs']
    assert sorted(definitions['spec_params_InstaboxSandbox']['properties']) == [
        'authority',
        'auto_suspend_after_seconds',
        'defer_loading',
        'delete_after_seconds',
        'description',
        'env',
        'gpu',
        'id',
        'mem_mib',
        'metadata',
        'org_id',
        'path_authority',
        'persistent_disk_gib',
        'snapshot_id',
        'template',
        'vcpus',
        'working_dir',
    ]


@pytest.mark.parametrize('source', [{'template': 'agent-browser'}, {'snapshot_id': 'snap_1'}])
def test_from_spec_forwards_the_spec_fields(source: dict[str, Any]) -> None:
    spec_fields: dict[str, Any] = {
        'id': 'sandbox',
        'description': 'an instabox sandbox',
        'vcpus': 2,
        'mem_mib': 4096,
        'persistent_disk_gib': 20,
        'org_id': 'org_1',
        'metadata': {'team': 'growth'},
        'auto_suspend_after_seconds': 300,
        'delete_after_seconds': 3600,
        'gpu': 'l4',
        'working_dir': '/data/home/work',
        'env': {'FOO': 'bar'},
        **source,
    }
    assert InstaboxSandbox[None].from_spec(**spec_fields) == InstaboxSandbox[None](**spec_fields)
