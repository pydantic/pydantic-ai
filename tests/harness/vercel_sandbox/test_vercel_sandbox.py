"""Public Vercel Sandbox workspace capability tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import anyio
import pytest

from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RunUsage
from pydantic_ai.workspaces import WorkspaceRef
from pydantic_ai_harness.coder import Coder
from pydantic_ai_harness.shell import Shell
from pydantic_ai_harness.vercel_sandbox import VercelSandbox, VercelSandboxBackend
from tests._timeouts import READINESS_WAIT_TIMEOUT

from .._tool_calls import call_tools
from .fake_vercel import FakeVercel


def _ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


async def _touch(ctx: RunContext[None]) -> str:
    await ctx.workspace.write_bytes('note', b'kept')
    return 'ok'


def test_capability_repr_hides_command_environment() -> None:
    assert 'secret-sentinel' not in repr(VercelSandbox(env={'TOKEN': 'secret-sentinel'}))


def test_root_package_exports_the_capability_and_backend() -> None:
    import pydantic_ai_harness

    assert pydantic_ai_harness.VercelSandbox is VercelSandbox
    assert pydantic_ai_harness.VercelSandboxBackend is VercelSandboxBackend
    assert {'VercelSandbox', 'VercelSandboxBackend'} <= set(pydantic_ai_harness.__all__)


@pytest.mark.parametrize(
    ('build', 'message'),
    [
        (lambda: VercelSandbox[None](working_dir='repo'), 'working_dir must be an absolute POSIX path'),
        (lambda: VercelSandbox[None](vcpus=0), 'vcpus must be an integer of at least 1'),
        (
            lambda: VercelSandbox[None](execution_time_limit=True),
            'execution_time_limit must be an integer of at least 1',
        ),
        (lambda: VercelSandbox[None](defer_loading=True, id='sandbox'), 'does not support `defer_loading=True`'),
    ],
)
def test_invalid_settings_fail_at_construction(build: Callable[[], VercelSandbox[None]], message: str) -> None:
    with pytest.raises(UserError, match=message):
        build()


@pytest.mark.parametrize(
    ('env', 'error'), [({'PORT': 3000}, TypeError), ({'': 'empty'}, ValueError), ({'A': 'nul\0'}, ValueError)]
)
def test_invalid_env_fails_at_construction(env: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error, match='env'):
        VercelSandbox(env=env)  # pyright: ignore[reportArgumentType]


async def test_capability_is_lazy_and_forwards_options(host: FakeVercel, tmp_path: Path) -> None:
    directory = str(tmp_path.resolve() / 'work')
    capability = VercelSandbox[None](
        image='node24', vcpus=4, persistent=False, execution_time_limit=600, working_dir=directory, env={'A': 'b'}
    )
    backend = capability.get_workspace(_ctx(), ref=None)
    assert isinstance(backend, VercelSandboxBackend)
    assert not host.create_names
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    options = host.only.create_options
    assert options is not None and options['resources'] is not None
    assert (options['image'], options['resources'].vcpus, options['persistent'], options['execution_time_limit']) == (
        'node24',
        4,
        False,
        600,
    )
    assert await backend.working_dir() == directory


async def test_a_foreign_ref_is_declined() -> None:
    assert VercelSandbox[None]().get_workspace(_ctx(), ref=WorkspaceRef(provider='daytona', id='x')) is None


async def test_backend_for_a_ref_attaches_with_the_capability_settings(host: FakeVercel, tmp_path: Path) -> None:
    host.add()
    directory = tmp_path.resolve() / 'work'
    directory.mkdir()
    capability = VercelSandbox[None](working_dir=str(directory), env={'A': 'b'})
    backend = capability.backend(WorkspaceRef(provider='vercel', id='existing'))
    assert (await backend.run(['sh', '-c', 'printf %s "$A"'])).stdout == 'b'
    assert await backend.working_dir() == str(directory)
    assert not host.create_names
    await backend.aclose()


async def test_an_agent_that_never_uses_the_workspace_creates_nothing(fake_vercel: FakeVercel) -> None:
    result = await Agent(TestModel(custom_output_text='done'), capabilities=[VercelSandbox()]).run('hello')
    assert result.output == 'done'
    assert not fake_vercel.create_names and not fake_vercel.clients


async def test_the_run_closes_the_client_it_opened_and_the_result_workspace_reopens(host: FakeVercel) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[VercelSandbox()]
    )
    result = await agent.run('go')
    assert result.workspace.ref == WorkspaceRef(provider='vercel', id=host.only.name)
    # The run keeps one client across its operations and closes it at the end.
    assert [client.closed for client in host.clients] == [True]

    # After the run nothing would close the backend, so each operation closes its own client.
    assert await result.workspace.read_bytes('note') == b'kept'
    assert len(host.clients) > 1 and all(client.closed for client in host.clients)
    assert len(host.create_names) == 1


async def test_a_backend_used_outside_a_run_closes_its_client_after_each_operation(host: FakeVercel) -> None:
    # What a Temporal activity does: rebuild the backend from the ref, use it, and drop it.
    backend = VercelSandbox[None]().get_workspace(_ctx(), ref=None)
    assert isinstance(backend, VercelSandboxBackend)
    await backend.run(['touch', 'note'])
    assert [client.closed for client in host.clients] == [True]

    attached = VercelSandbox[None]().get_workspace(_ctx(), ref=backend.ref)
    assert isinstance(attached, VercelSandboxBackend)
    # Concurrent operations share one client, closed once the last of them ends.
    first, second = await asyncio.gather(attached.run(['test', '-f', 'note']), attached.working_dir())
    assert (first.exit_code, second) == (0, str(host.host_root))
    assert [client.closed for client in host.clients] == [True, True]


async def test_the_run_leaves_a_supplied_workspace_open(host: FakeVercel) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[VercelSandbox()]
    )
    await agent.run('go', workspace=VercelSandboxBackend())
    assert [client.closed for client in host.clients] == [False]


async def test_a_child_run_leaves_the_parent_runs_client_open(host: FakeVercel) -> None:
    child = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[VercelSandbox()]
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
        capabilities=[VercelSandbox()],
    )
    await parent.run('go')
    assert closed_after_child == [[False]]
    assert [client.closed for client in host.clients] == [True]


async def test_a_cancelled_run_closes_its_client(host: FakeVercel, tmp_path: Path) -> None:
    async def long_command(ctx: RunContext[None]) -> str:
        return (await ctx.workspace.run(['sh', '-c', 'touch started; exec sleep 30'])).stdout

    agent = Agent(
        TestModel(call_tools=['long_command']),
        deps_type=type(None),
        tools=[long_command],
        capabilities=[VercelSandbox()],
    )
    task = asyncio.create_task(agent.run('go'))
    with anyio.fail_after(READINESS_WAIT_TIMEOUT):
        # real-wait: the file is made by a real subprocess, which signals nothing else
        while not (tmp_path / 'started').exists():
            await asyncio.sleep(0.01)
    task.cancel()
    with anyio.fail_after(READINESS_WAIT_TIMEOUT), pytest.raises(asyncio.CancelledError):
        await task
    assert [client.closed for client in host.clients] == [True]


async def test_continuing_the_history_attaches_to_the_same_sandbox(host: FakeVercel) -> None:
    agent = Agent(
        TestModel(call_tools=['_touch']), deps_type=type(None), tools=[_touch], capabilities=[VercelSandbox()]
    )
    first = await agent.run('touch')
    second = await agent.run('continue', message_history=first.all_messages())
    assert len(host.create_names) == 1
    assert second.workspace.ref == first.workspace.ref


async def test_history_in_a_vercel_sandbox_without_the_capability_names_it() -> None:
    history: list[ModelMessage] = [
        ModelRequest(parts=[UserPromptPart('hi')]),
        ModelResponse(parts=[TextPart('ok')], workspace_ref=WorkspaceRef(provider='vercel', id='sandbox-1')),
    ]
    agent = Agent(TestModel(), capabilities=[Shell()])
    with pytest.raises(UserError, match=r'workspace `vercel:sandbox-1`.*\(such as `VercelSandbox\(\)`\)'):
        await agent.run('again', message_history=history)


async def test_coder_works_in_the_sandbox(host: FakeVercel, tmp_path: Path) -> None:
    results = await call_tools(
        [VercelSandbox(), Coder()],
        [
            ('write_file', {'path': 'hello.sh', 'content': 'echo hi from the sandbox\n'}),
            ('shell', {'command': 'sh hello.sh'}),
        ],
    )
    assert 'hi from the sandbox' in results[1]
    assert (tmp_path / 'hello.sh').read_text() == 'echo hi from the sandbox\n'
